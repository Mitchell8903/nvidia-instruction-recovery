#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

#define CAP 10000

__global__ void axpy(char *ptr) { printf("%c\n", ptr[0]); }

int main(int argc, char *argv[]) {
  char *device_ptr, *temp;

  cudaMalloc(&device_ptr, 10);
  cudaMemcpy(device_ptr, "1234567", 4, cudaMemcpyHostToDevice);
  axpy<<<1, 1>>>(device_ptr);

  char *copied_ptr = device_ptr;
  cudaFree(device_ptr);
  cudaDeviceSynchronize();

  for (int i = 0; i < CAP; i++) {
    cudaMalloc(&temp, 10);
  }

  axpy<<<1, 1>>>(copied_ptr);
  cudaDeviceSynchronize();
  printf("%s\n", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
