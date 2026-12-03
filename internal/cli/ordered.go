package cli

import (
	"context"
	"fmt"
	"sync"
)

// lookAheadFactor is how many results per worker may be computed ahead of the next one
// to emit.
const lookAheadFactor = 4

// orderedResult is the outcome of work for one account.
type orderedResult[T any] struct {
	value T
	err   error
}

// orderedJob asks a worker for the result of one account.
type orderedJob[T any] struct {
	account uint64
	result  chan<- orderedResult[T]
}

// orderedRange calls work for every account in [minAccount, maxAccount) on up to
// parallel goroutines and passes the results to emit in account order, as soon as the
// next one in order is ready. emit runs on the calling goroutine. At most 4*parallel
// results are computed ahead of emit.
//
// The first error in account order (from work or emit), or the error of ctx once it is
// done, stops everything and is returned: every account before a failing one has been
// emitted, none after it. No goroutine is left running when orderedRange returns.
func orderedRange[T any](
	ctx context.Context,
	minAccount, maxAccount uint64,
	parallel int,
	work func(ctx context.Context, account uint64) (T, error),
	emit func(account uint64, value T) error,
) error {
	if parallel <= 0 {
		return fmt.Errorf("invalid max-parallel %d", parallel)
	}

	if err := ctx.Err(); err != nil {
		return err
	}

	if maxAccount <= minAccount {
		return nil
	}

	// More workers than accounts would only idle.
	workers := parallel
	if count := maxAccount - minAccount; count < uint64(workers) {
		workers = int(count)
	}

	workCtx, cancel := context.WithCancel(ctx)

	var wg sync.WaitGroup

	// On every way out: stop the goroutines, then wait for them.
	defer wg.Wait()
	defer cancel()

	var (
		// window holds one slot per account that was handed out and is not emitted yet.
		window = make(chan struct{}, lookAheadFactor*workers)
		jobs   = make(chan orderedJob[T])
		// pending are the results still to come, in account order.
		pending = make(chan (<-chan orderedResult[T]), cap(window))
	)

	wg.Go(func() {
		defer close(pending)
		defer close(jobs)

		for account := minAccount; account < maxAccount; account++ {
			select {
			case window <- struct{}{}:
			case <-workCtx.Done():
				return
			}

			result := make(chan orderedResult[T], 1)
			// Never blocks: every queued result holds a slot of window.
			pending <- result

			select {
			case jobs <- orderedJob[T]{account: account, result: result}:
			case <-workCtx.Done():
				return
			}
		}
	})

	for range workers {
		wg.Go(func() {
			for job := range jobs {
				if err := workCtx.Err(); err != nil {
					job.result <- orderedResult[T]{err: err}

					continue
				}

				value, err := work(workCtx, job.account)
				job.result <- orderedResult[T]{value: value, err: err}
			}
		})
	}

	account := minAccount

	for result := range pending {
		var res orderedResult[T]

		select {
		case res = <-result:
		case <-workCtx.Done():
			return ctx.Err()
		}

		if err := ctx.Err(); err != nil {
			return err
		}

		if res.err != nil {
			return res.err
		}

		if err := emit(account, res.value); err != nil {
			return err
		}

		<-window

		account++
	}

	// The queue also ends when ctx stopped it before the last account.
	return ctx.Err()
}
