#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

#define DEPTH 7

__device__ char *create_invalid_ptr(int d = 0) {
  printf("%d\n", d);
  char ptr[2] = "d";
  if (d < DEPTH) {
    return create_invalid_ptr(d + 1);
  } else {
    return ptr;
  }
}

__global__ void axpy() {
  char *ptr = create_invalid_ptr();
  printf("%p\n", ptr);
  printf("%c\n", ptr[0]);
}

int main(int argc, char *argv[]) {
  axpy<<<1, 1>>>();
  cudaDeviceSynchronize();
  printf("%s", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
