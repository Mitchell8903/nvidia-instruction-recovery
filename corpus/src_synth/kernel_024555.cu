// task: Perform batched matrix-vector multiplication (y_batch = X_batch * w) for double.
// injection_type: raw_data_race

// args:   X_batch: input batch of matrices, shape (N, M)
//        w:       weight vector, shape (M,)
//        y_batch: output batch of vectors, shape (N,)
// bounds: N > 0, M > 0
// launch: threads per block = (1, 1), blocks per grid = (N, 1)

extern "C" __global__ void kernel_entry(const double* X_batch, const double* w, double* y_batch, int N, int M) {
    int n = blockIdx.x;
    
    if (n >= N) return;

    double result = 0.0;
    for (int m = 0; m < M; ++m) {
        result += X_batch[n * M + m] * w[m];
    }
    // Remove the synchronization barrier
    y_batch[n] = result; // Race condition here: read from y_batch before write to it
}
