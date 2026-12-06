#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

__device__ void inner(char *outptr) {
  char ptr[16384] = "1234567890";
  printf("ptr inner: %p\n", ptr);
  int off = outptr - ptr;
  printf("offset: %d\n", off);
  char *outbound = ptr + off;
  printf("outbound: %p\n", outbound);
  printf("outbound access: %c\n", *outbound);
}

__global__ void axpy(int i) {
  char ptr[16384] = "abcdefghij";
  inner(ptr);
  printf("ptr outer: %p\n", ptr);
}

int main(int argc, char *argv[]) {
  axpy<<<1, 1>>>(11);
  cudaDeviceSynchronize();
  printf("%s", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
