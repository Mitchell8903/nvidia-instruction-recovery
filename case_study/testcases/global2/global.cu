#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

__global__ void axpy(char *ptr) {
  printf("%p\n", ptr+0x204);
  printf("%c\n", *(ptr+0x204));
}

int main(int argc, char *argv[]) {
  char *device_ptr, *adj_ptr;
  cudaMalloc(&device_ptr, 0x200);
  cudaMalloc(&adj_ptr, 0x200);
  printf("%p %p\n", device_ptr, adj_ptr);
  cudaMemcpy(device_ptr, "1234567", 4, cudaMemcpyHostToDevice);
  axpy<<<1, 1>>>(device_ptr);
  cudaDeviceSynchronize();
  printf("%s", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
