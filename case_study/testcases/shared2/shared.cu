#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

__global__ void axpy(int i) {
  __shared__ char ptr[16384];
  __shared__ char ptr2[16384];
  memcpy(ptr, "HelloWorld", 11);
  memcpy(ptr2, "123456789", 11);
  printf("ptr1: %p ptr2: %p\n", ptr, ptr2);
  printf("Local memory: %c\n", ptr[i]);
}

int main(int argc, char *argv[]) {
  axpy<<<1, 1>>>(16384);
  cudaDeviceSynchronize();
  printf("%s", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
