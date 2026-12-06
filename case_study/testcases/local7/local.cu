#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

__global__ void axpy(int i) {
  char ptr[11] = "1234567890";
  char ptr1[11] = "abcdefghij";
  char ptr2[11] = "ABCDEFGHIJ";
  printf("ptr: %p ptr1: %p ptr2: %p\n", ptr, ptr1, ptr2);
  printf("Local memory: %c\n", ptr[i]);
}

int main(int argc, char *argv[]) {
  axpy<<<1, 1>>>(23);
  cudaDeviceSynchronize();
  printf("%s", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
