// task: Compute PBKDF2 with HMAC-SHA256, 100000 iterations (batched, using `__vadd` for partial sums)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pass: input password (char*), len: password length (int),
//         salt: input salt (char*), slen: salt length (int),
//         out: output buffer (unsigned char*), rounds: number of iterations (int)
// bounds: pass, salt, out are not null, 1 <= len <= 255, 1 <= slen <= 255, rounds > 0
// launch: grid size matches number of blocks needed for the data

extern "C" __global__ void kernel_entry(
    const char* pass, int len,
    const char* salt, int slen,
    unsigned char* out, int rounds)
{
    int tid = threadIdx.x;
    if (tid < len) {
        out[tid] = pass[tid]; // Original line
        out[tid + 1] = pass[tid]; // Out-of-bounds read introduced here
    }
}
