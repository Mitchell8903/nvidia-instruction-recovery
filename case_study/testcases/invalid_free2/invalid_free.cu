#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

struct test_struct {
  int a;
  float *b;
};

__global__ void kernel(struct test_struct *ptr) {
  ptr->b = ptr->b + 0x1003;
  printf("%p\n", ptr->b);
}

int main(int argc, char *argv[]) {
  char *device_ptr;
  cudaError_t err = cudaMalloc((void **)&device_ptr, sizeof(test_struct));
  if (err != cudaSuccess) {
    std::cerr << "Error allocating device memory: " << cudaGetErrorString(err)
              << std::endl;
    return -1;
  }
  float *float_buf;
  err = cudaMalloc((void **)&float_buf, 1000 * sizeof(float));
  if (err != cudaSuccess) {
    std::cerr << "Error reallocating device memory: " << cudaGetErrorString(err)
              << std::endl;
    cudaFree(device_ptr);
    return -1;
  }
  cudaMemcpy(&((test_struct *)device_ptr)->b, &float_buf, sizeof(float *),
             cudaMemcpyHostToDevice);
  kernel<<<1, 1>>>((test_struct *)device_ptr);
  cudaMemcpy(&float_buf, &((test_struct *)device_ptr)->b, sizeof(float *),
             cudaMemcpyDeviceToHost);

  cudaFree(float_buf);
  cudaFree(device_ptr);
  cudaDeviceSynchronize();
  return 0;
}
