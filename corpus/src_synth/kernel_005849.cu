// task: Big integer addition (A + B) for 1024-bit values, 32-bit limbs.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args: A - pointer to input big integer A, B - pointer to input big integer B, C - pointer to output big integer C
// bounds: A, B, and C are arrays of 32-bit integers with at least 1024/32 = 32 elements each
// launch: grid stride loop over all limbs
extern "C" __global__ void kernel_entry(int* A, int* B, int* C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long sum = (unsigned long long)(A[idx]) + B[idx];
    C[idx] = (int)sum & 0xFFFFFFFF; // Plain non-atomic write instead of atomicAdd
    bool carry = (sum >> 32) != 0;
    for (int i = idx + 1; i < 32 && carry; ++i) {
        sum = (unsigned long long)(A[i]) + B[i] + (carry ? 1 : 0);
        C[i] = (int)sum & 0xFFFFFFFF; // Plain non-atomic write instead of atomicAdd
        carry = (sum >> 32) != 0;
    }
}
