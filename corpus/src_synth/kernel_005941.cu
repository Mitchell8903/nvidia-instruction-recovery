// task: Batched ECDH shared secret generation (scalar multiplication of peer's public key).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   peerPubKey: pointer to peer's public key, shared memory base address for local point, shared memory size in bytes, scalar value for scalar multiplication, output buffer for result, batch size
// bounds: batch_size > 0, max_batch_size <= 1024, scalar_value is a valid elliptic curve scalar
// launch: grid stride loop

__device__ void addPoints(const int* peerPubKey, int* localPoint, const int* scalarValue, int* result) {
    const int index = threadIdx.x;
    if (index < 32) {
        __shared__ int sharedPeerPubKey[96];
        sharedPeerPubKey[index * 3] = peerPubKey[index * 3];
        sharedPeerPubKey[index * 3 + 1] = peerPubKey[index * 3 + 1];
        sharedPeerPubKey[index * 3 + 2] = peerPubKey[index * 3 + 2];

        __shared__ int sharedLocalPoint[96];
        sharedLocalPoint[index * 3] = localPoint[index * 3];
        sharedLocalPoint[index * 3 + 1] = localPoint[index * 3 + 1];
        sharedLocalPoint[index * 3 + 2] = localPoint[index * 3 + 2];

        // Removed the second __syncthreads()
        int x1, y1, z1;
        int x2, y2, z2;
        int x3, y3, z3;

        // Elliptic curve addition logic
        // (Assuming a simplified elliptic curve for demonstration)
        // x3 = (y1 - y2) * (x1 + x2) % p
        // y3 = (x1 - x2) * (z1 + z2) % p

        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(const int* peerPubKey, int* localPoint, const int* scalarValue, int* result, int batch_size) {
    for (int i = blockIdx.x; i < batch_size; i += gridDim.x * blockDim.x) {
        addPoints(peerPubKey + i * 3, localPoint + i * 3, scalarValue + i, result + i * 3);
    }
}
