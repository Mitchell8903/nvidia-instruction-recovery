// task: Merge sorted VCF records for a single chromosome, one block per merge segment.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vcf1: input VCF records from device memory (char*), nvcf1: number of VCF records in vcf1 (int), 
//         vcf2: input VCF records from device memory (char*), nvcf2: number of VCF records in vcf2 (int),
//         output: merged sorted VCF records output to device memory (char*)
// bounds: nvcf1 and nvcf2 are non-negative integers
// launch: grid-stride loop with block size at least 64

__device__ bool compareVCF(const char* vcf1, const char* vcf2) {
    // Simple comparison based on some field (e.g., position)
    return *vcf1 < *vcf2;
}

extern "C" __global__ void kernel_entry(char* vcf1, int nvcf1, char* vcf2, int nvcf2, char* output) {
    extern __shared__ char sharedMem[];
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    // Load data into shared memory
    for (int i = tid; i < nvcf1; i += stride) {
        sharedMem[i] = vcf1[i];
    }
    __syncthreads();

    if (tid >= nvcf2) return;
    for (int i = tid; i < nvcf2; i += stride) {
        sharedMem[nvcf1 + i] = vcf2[i]; // Removed the guard
    }
    __syncthreads();

    // Merge data from shared memory to output
    int pos1 = 0, pos2 = 0;
    for (int i = tid; i < nvcf1 + nvcf2; i += stride) {
        if (pos1 < nvcf1 && (pos2 >= nvcf2 || compareVCF(&sharedMem[pos1], &sharedMem[nvcf1 + pos2]))) {
            output[i] = sharedMem[pos1++];
        } else {
            output[i] = sharedMem[nvcf1 + pos2++];
        }
    }

    __syncthreads();
}
