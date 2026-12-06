#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

__global__ void axpy(int i) {
  __shared__ char ptr[11];
  __shared__ char ptr1[11];
  __shared__ char ptr2[11];
  memcpy(ptr, "HelloWorld", 11);
  memcpy(ptr1, "ABCDEFGHI", 11);
  memcpy(ptr2, "123456789", 11);
  printf("ptr: %p ptr1: %p ptr2: %p\n", ptr, ptr1, ptr2);
  printf("Local memory: %c\n", ptr[i]);
}

int main(int argc, char *argv[]) {
  axpy<<<1, 1>>>(23);
  cudaDeviceSynchronize();
  printf("%s", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
