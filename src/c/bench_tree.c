/*
 * Benchmark harness for the generated decision-tree classifier.
 *
 * Built by src/exp_deploy.py in a temporary directory that also contains
 *   final_model_tree.c  (generated classifier, copied from results/)
 *   test_rows.h         (generated: N_ROWS and the test rows as float)
 *
 * Output: line 1 = one predicted class digit per test row (for verification),
 *         then one line per timing run = nanoseconds per prediction.
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "final_model_tree.c"
#include "test_rows.h"

#define TIMING_RUNS 5

static double now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 1000;

    for (int i = 0; i < N_ROWS; i++) putchar('0' + predict_fault(ROWS[i]));
    putchar('\n');

    volatile long sink = 0;
    for (int run = 0; run < TIMING_RUNS; run++) {
        long acc = 0;
        double t0 = now_ns();
        for (int r = 0; r < reps; r++) {
            /* Memory barrier: forces the rows to be re-read every repetition, so the
               compiler cannot hoist the (pure) inner loop out of the repetition loop. */
            __asm__ volatile("" ::: "memory");
            for (int i = 0; i < N_ROWS; i++) acc += predict_fault(ROWS[i]);
        }
        double t1 = now_ns();
        sink += acc;
        printf("%.4f\n", (t1 - t0) / ((double)reps * N_ROWS));
    }
    return sink == -1;
}
