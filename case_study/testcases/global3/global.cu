#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

__global__ void axpy(char *ptr) {
  printf("%c\n", *(ptr+1028));
}

int main(int argc, char *argv[]) {
  char *device_ptr;
  cudaMalloc(&device_ptr, 1025);
  printf("%p\n", device_ptr);
  cudaMemcpy(device_ptr, "0123456789\0", 11, cudaMemcpyHostToDevice);
  axpy<<<1, 1>>>(device_ptr);
  cudaDeviceSynchronize();
  printf("%s", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
