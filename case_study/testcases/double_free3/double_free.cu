#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

#define CAP 5000

__global__ void axpy(char *ptr) { printf("%c\n", ptr[0]); }

int main(int argc, char *argv[]) {
  char *device_ptr[CAP], *device_ptr2[CAP];
  for (int i = 0; i < CAP; i++) {
    cudaMalloc(&device_ptr[i], 10);
    cudaMemcpy(device_ptr[i], "1234567", 4, cudaMemcpyHostToDevice);
  }
  int chosen = rand() % CAP;
  axpy<<<1, 1>>>(device_ptr[chosen]);
  cudaFree(device_ptr[chosen]);
  for (int i = 0; i < CAP; i++) {
    cudaMalloc(&device_ptr2[i], 10);
    cudaMemcpy(device_ptr2[i], "1234567", 4, cudaMemcpyHostToDevice);
  }
  char *copied_ptr = device_ptr[chosen];
  cudaFree(copied_ptr);
  axpy<<<1, 1>>>(device_ptr[chosen]);
  cudaDeviceSynchronize();
  return 0;
}
