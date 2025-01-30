from tqdm import tqdm
import torch
import os

class TrainerMIP():

    def __init__(self, config, model, optimizer, criterion, metrics_func, scheduler, wandb_run):
        self.config = config
        self.net = model
        self.criterion = criterion
        self.scheduler = scheduler

        self.metrics_calc_train = None
        self.metrics_calc_val = None
        if metrics_func is not None:
            self.metrics_calc_train = metrics_func(wandb_run, 'train')
            self.metrics_calc_val = metrics_func(wandb_run, 'val')

        # Training stages
        self.training_stages = [
            {
                'epochs': 50,  # Initial frozen training
                'lr': config.lr_initial,
                'unfreeze_stages': 0,
                'description': 'Initial training (frozen backbone)'
            },
            {
                'epochs': 150,  # Stage 1: Unfreeze last few layers
                'lr': config.lr_finetune,
                'unfreeze_stages': 3,
                'description': 'Fine-tuning (last 3 stages)'
            },
            {
                'epochs': 300,  # Stage 2: Unfreeze more layers
                'lr': config.lr_finetune * 0.5,
                'unfreeze_stages': 6,
                'description': 'Fine-tuning (last 6 stages)'
            },
            {
                'epochs': 500,  # Stage 3: Full fine-tuning
                'lr': config.lr_finetune * 0.1,
                'unfreeze_stages': -1,  # All layers
                'description': 'Full fine-tuning'
            }
        ]

        self.total_epochs = sum(stage['epochs'] for stage in self.training_stages)
        self.current_epoch = 0


    def train_epoch(self, model, criterion, optimizer, train_loader, device=torch.device('cuda'), dtype=torch.float, logger=None):
        model.train()

        for batch_idx, (inputs, targets, extras) in tqdm(
                enumerate(train_loader), total=len(train_loader), desc="Batches", leave=False):
            inputs, targets = inputs.to(device, dtype), targets.to(device, dtype)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            if logger:
                logger(outputs, targets, extras, loss.item())

    def val_epoch(self, model, criterion, val_loader, device=torch.device('cuda'), dtype=torch.float, logger=None):
        model.eval()

        with torch.no_grad():
            for batch_idx, (inputs, targets, extras) in tqdm(
                    enumerate(val_loader), total=len(val_loader), desc="Batches", leave=False):
                inputs, targets = inputs.to(device, dtype), targets.to(device, dtype)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                if logger:
                    logger(outputs, targets, extras, loss.item())

    def train(self, train_loader, train_set, val_loader, val_set, savename):
       for stage in self.training_stages:
            print(f"\nStarting {stage['description']}")
            
            # Update model unfreezing
            self.net.unfreeze_stages(stage['unfreeze_stages'])
            
            # Optimizer with different learning rates
            param_groups = [
                {'params': self.net.input_layer.parameters(), 'lr': stage['lr'] * 10},
                {'params': self.net.base.classifier.parameters(), 'lr': stage['lr'] * 5},
                {'params': self.net.base.features[1:].parameters(), 'lr': stage['lr']}
            ]
            
            optimizer = torch.optim.AdamW(param_groups, weight_decay=self.config.weight_decay)
            
            # Train for this stage's epochs
            for epoch in tqdm(range(stage['epochs'])):
                self.train_epoch(self.net, self.criterion, optimizer, train_loader,
                        device=self.config.device, dtype=self.config.dtype,
                        logger=self.metrics_calc_train)
                
                self.metrics_calc_train.log_epoch()
                
                self.val_epoch(self.net, self.criterion, val_loader,
                        device=self.config.device, dtype=self.config.dtype,
                        logger=self.metrics_calc_val)
                val_loss = self.metrics_calc_val.log_epoch()
                
                # Save checkpoints
                if self.config.save_checkpoint and (epoch + self.current_epoch) % self.config.checkpoint_per_epochs == 0:
                    checkpoint_file = os.path.join(self.config.checkpoint_dir, 
                                                f'stage{len(self.training_stages)}_epoch{epoch+self.current_epoch}.pth')
                    
                    # Create checkpoint dict with safe loss access
                    checkpoint_dict = {
                        'epoch': self.current_epoch + epoch,
                        'model_state_dict': self.net.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                    }
                    
                    # Add losses if available
                    if hasattr(self.metrics_calc_train, 'losses') and len(self.metrics_calc_train.losses) > 0:
                        checkpoint_dict['train_loss'] = self.metrics_calc_train.losses[-1]
                    if val_loss is not None:
                        checkpoint_dict['val_loss'] = val_loss
                        
                    torch.save(checkpoint_dict, checkpoint_file)
                    print(f"Saved checkpoint: {checkpoint_file}")
                
            self.current_epoch += stage['epochs']