// task: Multi-area energy trading market simulation (bid/offer matching, double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   bid[0]: bids array, bid[1]: bids sizes array, offer[0]: offers array, offer[1]: offers sizes array, result[0]: matched trades array, result[1]: number of matched trades
// bounds: bid sizes and offer sizes are non-negative integers, the size of result arrays is at least the sum of the smallest of bid sizes and offer sizes
// launch: grid stride loop with no shared memory, each thread processes one element of bid or offer
extern "C" __global__ void kernel_entry(const double* bid, const int* bid_sizes, const double* offer, const int* offer_sizes, double* result, int* matched_trades) {
    int bid_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (bid_idx >= bid_sizes[0]) return;

    long long offer_idx = 0;
    while (offer_idx < offer_sizes[0] && offer[offer_idx] > bid[bid_idx]) {
        offer_idx++;
    }

    if (offer_idx < offer_sizes[0]) {
        double trade_amount = fmin(bid[bid_idx], offer[offer_idx]);
        result[*matched_trades * 2] = trade_amount; // OOB write here
        result[*matched_trades * 2 + 1] = bid[bid_idx];
        (*matched_trades)++;
    }
}
