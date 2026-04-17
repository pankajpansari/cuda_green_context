#include <cuda_runtime_api.h>
#include <stdio.h>
#include <iostream>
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


void launch_kernels_on_streams(cudaStream_t stream1, cudaStream_t stream2) {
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

  std::cout << "Sum value = " << C_add[0] << std::endl;
  std::cout << "Mul value = " << C_mul[0] << std::endl;

  CUDA_CHECK(cudaFree(devA));
  CUDA_CHECK(cudaFree(devB));
  CUDA_CHECK(cudaFree(devC_add));
  CUDA_CHECK(cudaFree(devC_mul));
  CUDA_CHECK(cudaFreeHost(A));
  CUDA_CHECK(cudaFreeHost(B));
  CUDA_CHECK(cudaFreeHost(C_add));
  CUDA_CHECK(cudaFreeHost(C_mul));
  
}

int main()
{
  int current_device = 0;

  CUDA_CHECK(cudaSetDevice(current_device));

  cudaDevResource initial_SM_resources = {};
  
  CUDA_CHECK(cudaDeviceGetDevResource(current_device, &initial_SM_resources, cudaDevResourceTypeSm));
                                  
  std::cout << "Initial SM resources: " << initial_SM_resources.sm.smCount << " SMs" << std::endl;

  std::cout << "Min SM partition size: " << initial_SM_resources.sm.minSmPartitionSize << " SMs" << std::endl;

  int nbGroups = 2;
  unsigned int default_split_flags = 0;
  
  cudaDevResource remainder {};
  cudaDevResource result_use_case[2] = {{}, {}};

  cudaDevSmResourceGroupParams group_params_use_case[2] = {{.smCount = 36}, {.smCount = 36}};

  CUDA_CHECK(cudaDevSmResourceSplit(result_use_case, nbGroups, &initial_SM_resources, &remainder, default_split_flags, group_params_use_case));

  assert(remainder.sm.smCount == 0);

  // Generate resource descriptors for each resource
  cudaDevResourceDesc_t resource_desc1 {};
  cudaDevResourceDesc_t resource_desc2 {};

  CUDA_CHECK(cudaDevResourceGenerateDesc(&resource_desc1, &result_use_case[0], 1));
  CUDA_CHECK(cudaDevResourceGenerateDesc(&resource_desc2, &result_use_case[1], 1));

  // Create green context
  cudaExecutionContext_t green_ctx1 {};
  cudaExecutionContext_t green_ctx2 {};
  
  CUDA_CHECK(cudaGreenCtxCreate(&green_ctx1, resource_desc1, current_device, 0));
  CUDA_CHECK(cudaGreenCtxCreate(&green_ctx2, resource_desc2, current_device, 0));


  // Create stream for each green ctx
  cudaStream_t stream1, stream2;
  CUDA_CHECK(cudaExecutionCtxStreamCreate(&stream1, green_ctx1, cudaStreamDefault, 0));
  CUDA_CHECK(cudaExecutionCtxStreamCreate(&stream2, green_ctx2, cudaStreamDefault, 0));

  launch_kernels_on_streams(stream1, stream2);

  CUDA_CHECK(cudaStreamDestroy(stream1));
  CUDA_CHECK(cudaStreamDestroy(stream2));

  CUDA_CHECK(cudaExecutionCtxDestroy(green_ctx1));
  CUDA_CHECK(cudaExecutionCtxDestroy(green_ctx2));

  return 0;
  
}
