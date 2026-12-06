#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

#define CAP 10000

__global__ void axpy(char *ptr) { printf("%c\n", ptr[0]); }

int main(int argc, char *argv[]) {
  char *device_ptr, *temp;
  int chosen = rand() % CAP;
  for (int i = 0; i < CAP; i++) {
    cudaMalloc(&temp, 10);
    if (i == chosen) {
      device_ptr = temp;
      cudaFree(temp);
    }
  }
  axpy<<<1, 1>>>(device_ptr);
  cudaDeviceSynchronize();
  printf("%s\n", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
