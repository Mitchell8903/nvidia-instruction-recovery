// task: AES-128 XTS encrypt large disk sector (cooperative groups)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define SECTOR_SIZE 512
#define KEY_SIZE 16

__device__ __forceinline__ void aes128_xts_encrypt(
    const unsigned char *key,
    const unsigned char *iv,
    unsigned char *data,
    int data_len)
{
    // AES-128 encryption function (not provided here)
}

extern "C" __global__ void kernel_entry(
    const unsigned char *key,
    const unsigned char *iv,
    unsigned char *data,
    int data_len)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= data_len) return;

    aes128_xts_encrypt(key, iv, &data[tid], 1);

    __syncthreads(); // <-- Barrier-divergence injected here
}
