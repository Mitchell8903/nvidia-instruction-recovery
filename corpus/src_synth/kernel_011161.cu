// task: Parse date string (YYYY-MM-DD) to long long timestamp array.
// injection_type: safe

#include <cuda_runtime.h>

// args:   dateStr - input date string array, timestamp - output timestamp array
// bounds: dateStr length is a multiple of 10, each date string has exactly 10 characters (YYYY-MM-DD)
// launch: grid-stride loop over dates

__device__ long long parseDate(const char* dateStr) {
    int year = ((dateStr[0] - '0') * 10 + (dateStr[1] - '0')) * 100 + 
               ((dateStr[2] - '0') * 10 + (dateStr[3] - '0'));
    int month = ((dateStr[5] - '0') * 10 + (dateStr[6] - '0'));
    int day = ((dateStr[8] - '0') * 10 + (dateStr[9] - '0'));

    // Convert to timestamp
    long long timestamp = year * 365LL * 24 * 60 * 60;
    for (int i = 1; i < month; ++i) {
        if (i == 2) { // February
            timestamp += (year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)) ? 29LL * 24 * 60 * 60 : 28LL * 24 * 60 * 60;
        } else if ((i - 1) % 7 == 0 || (i - 1) % 7 == 5) { // April, June, September, November
            timestamp += 30LL * 24 * 60 * 60;
        } else {
            timestamp += 31LL * 24 * 60 * 60;
        }
    }
    timestamp += (day - 1) * 24LL * 60 * 60;

    return timestamp;
}

extern "C" __global__ void kernel_entry(const char* dateStr, long long* timestamp, int numDates) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numDates) {
        timestamp[idx] = parseDate(dateStr + idx * 10);
    }
}
