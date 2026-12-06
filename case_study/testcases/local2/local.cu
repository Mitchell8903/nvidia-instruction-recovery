#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

__global__ void axpy(int i) {
  char ptr[11] = "1234567890";
  char ptr2[11] = "abcdefghij";
  printf("ptr1: %p\n", ptr);
  printf("Local memory: %c\n", ptr[i]);
}

int main(int argc, char *argv[]) {
  axpy<<<1, 1>>>(11);
  cudaDeviceSynchronize();
  printf("%s", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
