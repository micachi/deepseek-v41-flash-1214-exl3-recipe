FROM spark-pytorch:26.07
ENV TORCH_CUDA_ARCH_LIST= 12.1a
ENV MAX_JOBS=4
ENV PIP_NO_CACHE_DIR=1
RUN pip install --no-cache-dir ninja packaging wheel setuptools datasets huggingface_hub tqdm \
 && pip install --no-cache-dir --no-build-isolation exllamav3==1.5.4
