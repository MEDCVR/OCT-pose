# Base image
#FROM chrischoy/minkowski_engine:latest

# Create the working directory inside the container
#WORKDIR /home/code-libs/pose/

#ENV MAX_JOBS=2
# Install Swin3D
#RUN git clone https://github.com/microsoft/Swin3D.git
#RUN cd Swin3D; python setup.py install

# Copy requirements2.txt into the container during the build process
#COPY requirements2.txt /home/code-libs/pose/

##### SPCONV DOCKER
# Base image with CUDA and cuDNN
FROM nvidia/cuda:11.8.0-devel-ubuntu20.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHON_VERSION=3.8

# Install basic dependencies
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-dev \
    build-essential \
    cmake \
    git \
    wget \
    curl && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Create a symbolic link for python3
RUN ln -s /usr/bin/python3 /usr/bin/python

# Install Python and pip dependencies
RUN pip3 install --upgrade pip

# Clone and install spconv
WORKDIR /workspace
#RUN git clone --recursive https://github.com/traveller59/spconv.git && \
#    cd spconv && \
#    git checkout v2.3.5 && \  
#    pip install -r requirements.txt && \
#    python setup.py bdist_wheel && \
#    pip install dist/*.whl
RUN pip install spconv-cu118	
# Verify installation
RUN python -c "import spconv; print(spconv.__version__)"

# Set the default working directory
WORKDIR /home/code-libs/pose/
ENV PYTHONPATH=/workspace/project

# Default command
CMD ["bash"]

# Install Python dependencies
COPY requirements2.txt /home/code-libs/pose/
RUN pip install -r requirements2.txt





