# Base image
FROM chrischoy/minkowski_engine:latest

# Create the working directory inside the container
WORKDIR /home/code-libs/pose/

ENV MAX_JOBS=2
# Install Swin3D
RUN git clone https://github.com/microsoft/Swin3D.git
RUN cd Swin3D; python setup.py install

# Copy requirements2.txt into the container during the build process
COPY requirements2.txt /home/code-libs/pose/

# Install Python dependencies
RUN pip install -r requirements2.txt





