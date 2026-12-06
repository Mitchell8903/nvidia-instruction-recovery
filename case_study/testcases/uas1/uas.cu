#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

__device__ __attribute__((noinline)) char* create_invalid_ptr() {
  char arr[10] = "deadbeef";
  char *ptr = arr;
  //printf("ptr: %p\n", (void*)ptr);
  return ptr;
}

__global__ void axpy() {
  char *ptr = create_invalid_ptr();
  printf("%lx\n", ptr);
  printf("%c\n", ptr[0]);
}

int main(int argc, char *argv[]) {
  axpy<<<1, 1>>>();
  cudaDeviceSynchronize();
  printf("%s", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
