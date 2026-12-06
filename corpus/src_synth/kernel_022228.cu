// task: Linear crossover on float chromosomes, generating two children (C1=aP1+bP2, C2=aP2+bP1).
// injection_type: safe

// args:   a - weight for parent 1, b - weight for parent 2, P1 - parent 1 chromosome, P2 - parent 2 chromosome, C1 - child 1 output, C2 - child 2 output, N - length of chromosomes
// bounds: N > 0 and is power of 2, 0.0 <= a, b <= 1.0
// launch: Grid size (N / blockDim.x), block size (blockDim.x)

extern "C" __global__ void kernel_entry(float a, float b, const float* P1, const float* P2, float* C1, float* C2, int N) {
    unsigned int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx < N) {
        C1[idx] = a * P1[idx] + b * P2[idx];
        C2[idx] = b * P1[idx] + a * P2[idx];
    }
}
