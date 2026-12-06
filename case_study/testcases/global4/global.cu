#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

__global__ void axpy(char *ptr) {
  printf("%c\n", *(ptr+0x400));
}

int main(int argc, char *argv[]) {
  char *device_ptr[3];
  cudaMalloc(&device_ptr[0], 0x200);
  cudaMalloc(&device_ptr[1], 0x200);
  cudaMalloc(&device_ptr[2], 0x200);
  printf("%p\n", device_ptr[0]);
  cudaMemcpy(device_ptr[0], "0123456789\0", 11, cudaMemcpyHostToDevice);
  axpy<<<1, 1>>>(device_ptr[0]);
  cudaDeviceSynchronize();
  printf("%s", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
