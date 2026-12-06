// task: Evaluate (dp|dp) ERI block using McMurchie, double precision, loop unrolling.
// injection_type: raw_data_race

// args:   dp:       double pointer to input data, shape [n1*n2*n3*n4]
//        eri_block: double pointer to output ERI block, shape [n1*n2*n3*n4]
// bounds: n1 > 0, n2 > 0, n3 > 0, n4 > 0
// launch: dynamic grid and block size

extern "C" __global__ void kernel_entry(const double* dp, double* eri_block, int n1, int n2, int n3, int n4) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n1 * n2 * n3 * n4) return;

    int idx0 = i / (n2 * n3 * n4);
    int idx1 = (i - idx0 * n2 * n3 * n4) / (n3 * n4);
    int idx2 = (i - idx0 * n2 * n3 * n4 - idx1 * n3 * n4) / n4;
    int idx3 = i - idx0 * n2 * n3 * n4 - idx1 * n3 * n4 - idx2 * n4;

    double eri_val = 0.0;
    for (int p = 0; p < n1; ++p) {
        double val1 = dp[idx0 * n2 * n3 * n4 + idx1 * n3 * n4 + idx2 * n4 + p];
        for (int q = 0; q < n2; ++q) {
            double val2 = dp[p * n2 * n3 * n4 + idx1 * n3 * n4 + idx2 * n4 + q];
            for (int r = 0; r < n3; ++r) {
                double val3 = dp[p * n2 * n3 * n4 + q * n3 * n4 + idx2 * n4 + r];
                for (int s = 0; s < n4; ++s) {
                    double val4 = dp[p * n2 * n3 * n4 + q * n3 * n4 + r * n4 + s];
                    eri_val += val1 * val2 * val3 * val4;
                }
            }
        }
    }

    eri_block[i] = eri_val;  // Race here, as eri_val is not synchronized before write
}
