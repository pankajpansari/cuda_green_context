#include <cuda_runtime_api.h>
#include <stdio.h>
#include <assert.h>
#include <cuda/cmath>

#define CUDA_CHECK(expr_to_check) do {            \
    cudaError_t result  = expr_to_check;          \
    if(result != cudaSuccess)                     \
    {                                             \
        fprintf(stderr,                           \
                "CUDA Runtime Error: %s:%i:%d = %s\n", \
                __FILE__,                         \
                __LINE__,                         \
                result,\
                cudaGetErrorString(result));      \
    }                                             \
} while(0)

__global__ void vecAdd(float *A, float *B, float *C, int vectorLength)
{
  int workIndex = blockDim.x * blockIdx.x + threadIdx.x;

  if (workIndex < vectorLength)
  {
    C[workIndex] = A[workIndex] + B[workIndex];
  }
}

__global__ void vecMul(float *A, float *B, float *C, int vectorLength)
{
  int workIndex = blockDim.x * blockIdx.x + threadIdx.x;

  if (workIndex < vectorLength)
  {
    C[workIndex] = A[workIndex] * B[workIndex];
  }
}


int main()
{
  int vectorLength = 2048;

  float *A = nullptr;
  float *B = nullptr;
  float *C_add = nullptr;
  float *C_mul = nullptr;

  float *devA = nullptr;
  float *devB = nullptr;
  float *devC_add = nullptr;
  float *devC_mul = nullptr;
  
  CUDA_CHECK(cudaMallocHost(&A, vectorLength*sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&B, vectorLength*sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&C_add, vectorLength*sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&C_mul, vectorLength*sizeof(float)));

  for(int i = 0; i < vectorLength; i++) {
    A[i] = 1;
    B[i] = 2;
    C_add[i] = 0;
    C_mul[i] = 1;
  }

  CUDA_CHECK(cudaMalloc(&devA, vectorLength*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&devB, vectorLength*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&devC_add, vectorLength*sizeof(float)));
  CUDA_CHECK(cudaMalloc(&devC_mul, vectorLength*sizeof(float)));

  cudaStream_t stream1, stream2;
  CUDA_CHECK(cudaStreamCreate(&stream1));
  CUDA_CHECK(cudaStreamCreate(&stream2));

  cudaEvent_t event;
  cudaEventCreate(&event);

  CUDA_CHECK(cudaMemcpyAsync(devA, A, vectorLength*sizeof(float), cudaMemcpyDefault, stream1));
  CUDA_CHECK(cudaMemcpyAsync(devB, B, vectorLength*sizeof(float), cudaMemcpyDefault, stream1));
  
  CUDA_CHECK(cudaEventRecord(event, stream1));

  CUDA_CHECK(cudaStreamWaitEvent(stream2, event, 0));

  int threads = 256;
  int blocks = cuda::ceil_div(vectorLength, threads);
  vecAdd<<<blocks, threads, 0, stream1>>>(devA, devB, devC_add, vectorLength);
  vecMul<<<blocks, threads, 0, stream2>>>(devA, devB, devC_mul, vectorLength);
  
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(stream1));  
  CUDA_CHECK(cudaStreamSynchronize(stream2));  

  CUDA_CHECK(cudaMemcpyAsync(C_add, devC_add, vectorLength*sizeof(float), cudaMemcpyDefault, stream1));
  CUDA_CHECK(cudaMemcpyAsync(C_mul, devC_mul, vectorLength*sizeof(float), cudaMemcpyDefault, stream2));

  CUDA_CHECK(cudaStreamSynchronize(stream1));
  CUDA_CHECK(cudaStreamSynchronize(stream2));

  for(int i = 0; i < vectorLength; i++) {
    assert(C_add[i] == 3);
    assert(C_mul[i] == 2);
  }

  CUDA_CHECK(cudaFree(devA));
  CUDA_CHECK(cudaFree(devB));
  CUDA_CHECK(cudaFree(devC_add));
  CUDA_CHECK(cudaFree(devC_mul));
  CUDA_CHECK(cudaFreeHost(A));
  CUDA_CHECK(cudaFreeHost(B));
  CUDA_CHECK(cudaFreeHost(C_add));
  CUDA_CHECK(cudaFreeHost(C_mul));
  
  CUDA_CHECK(cudaStreamDestroy(stream1));
  CUDA_CHECK(cudaStreamDestroy(stream2));

  return 0;
}
