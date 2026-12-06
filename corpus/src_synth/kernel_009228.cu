// task: K-mer generation from RNA sequences (handling 'U' instead of 'T').
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seqs: input RNA sequences, k: size of K-mer, out: output K-mers
// bounds: seqs is aligned to 64 bytes, k <= 32, out has enough space for all K-mers
// launch: block size must be power of two and <= min(1024, k * 4)
extern "C" __global__ void kernel_entry(const char* __restrict__ seqs, int k, char* __restrict__ out) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long num_seqs = gridDim.x * blockDim.x;

    if (idx >= num_seqs) return;

    const char* seq = &seqs[idx];
    char* o = &out[idx * k];

    for (; seq < &seqs[num_seqs]; seq += blockDim.x) {
        for (int i = 0; i < k; ++i) { // Change i + idx >= num_seqs to i + idx > num_seqs
            if (i + idx > num_seqs) break;
            o[i] = (seq[i] == 'U') ? 'T' : seq[i];
        }
    }
}
