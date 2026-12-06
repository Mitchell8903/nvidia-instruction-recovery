#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <iostream>

int main(int argc, char *argv[]) {
  char *device_ptr = (char *)0x123458;
  cudaFree(device_ptr);
  cudaDeviceSynchronize();
  return 0;
}
