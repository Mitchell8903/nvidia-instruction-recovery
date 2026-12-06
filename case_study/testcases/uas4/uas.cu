#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

#define DEPTH 6

__device__ char *create_invalid_ptr(int d = 0) {
  printf("%d\n", d);
  char ptr[2] = "d";
  if (d < DEPTH) {
    char *p = create_invalid_ptr(d + 1);
    if (d == 3)
      printf("%c\n", p[0]);
    return p;
  } else {
    return ptr;
  }
}

__global__ void axpy() {
  char *ptr = create_invalid_ptr();
}

int main(int argc, char *argv[]) {
  axpy<<<1, 1>>>();
  cudaDeviceSynchronize();
  printf("%s", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
