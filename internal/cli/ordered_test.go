package cli

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// requireNoGoroutineLeak fails if a goroutine that orderedRange started is still running.
func requireNoGoroutineLeak(t *testing.T) {
	t.Helper()

	var stacks string

	deadline := time.Now().Add(5 * time.Second)

	for {
		buf := make([]byte, 1<<20)
		stacks = string(buf[:runtime.Stack(buf, true)])

		if !strings.Contains(stacks, "cli.orderedRange") {
			return
		}

		if time.Now().After(deadline) {
			break
		}

		time.Sleep(time.Millisecond)
	}

	require.Fail(t, "goroutines of orderedRange were left running", stacks)
}

func TestOrderedRangeKeepsOrder(t *testing.T) {
	cases := []struct {
		parallel int
		min, max uint64
	}{
		{parallel: 1, min: 0, max: 200},
		{parallel: 2, min: 10, max: 210},
		{parallel: 8, min: 1000, max: 1400},
		{parallel: 64, min: 5, max: 1005},
		// Fewer accounts than workers.
		{parallel: 64, min: 7, max: 10},
		{parallel: 8, min: 3, max: 4},
	}
	for _, c := range cases {
		t.Run(fmt.Sprintf("parallel-%d-accounts-%d", c.parallel, c.max-c.min), func(t *testing.T) {
			var inFlight, maxInFlight atomic.Int64

			emitted := make([]uint64, 0, c.max-c.min)

			err := orderedRange(t.Context(), c.min, c.max, c.parallel,
				func(_ context.Context, account uint64) (string, error) {
					now := inFlight.Add(1)
					defer inFlight.Add(-1)

					for {
						seen := maxInFlight.Load()
						if now <= seen || maxInFlight.CompareAndSwap(seen, now) {
							break
						}
					}

					time.Sleep(time.Duration(rand.IntN(300)) * time.Microsecond)

					return fmt.Sprintf("value-%d", account), nil
				},
				func(account uint64, value string) error {
					assert.Equal(t, fmt.Sprintf("value-%d", account), value)

					emitted = append(emitted, account)

					return nil
				})
			require.NoError(t, err)

			want := make([]uint64, 0, c.max-c.min)
			for account := c.min; account < c.max; account++ {
				want = append(want, account)
			}

			assert.Equal(t, want, emitted)
			assert.LessOrEqual(t, maxInFlight.Load(), int64(c.parallel))
			requireNoGoroutineLeak(t)
		})
	}
}

// TestOrderedRangeStreams checks that a result is emitted as soon as it is next in
// order, while later accounts are still being computed.
func TestOrderedRangeStreams(t *testing.T) {
	firstEmitted := make(chan struct{})

	err := orderedRange(t.Context(), 0, 4, 2,
		func(ctx context.Context, account uint64) (uint64, error) {
			if account == 0 {
				return account, nil
			}

			// Every later account waits for the first one to be emitted.
			select {
			case <-firstEmitted:
				return account, nil
			case <-ctx.Done():
				return 0, ctx.Err()
			case <-time.After(10 * time.Second):
				return 0, errors.New("account 0 was not emitted while others were computed")
			}
		},
		func(account uint64, _ uint64) error {
			if account == 0 {
				close(firstEmitted)
			}

			return nil
		})
	require.NoError(t, err)
}

func TestOrderedRangeWorkError(t *testing.T) {
	const failing = 57

	errFirst := errors.New("account 57 failed")
	errLater := errors.New("account 60 failed")

	for _, parallel := range []int{1, 2, 8, 64} {
		t.Run(fmt.Sprintf("parallel-%d", parallel), func(t *testing.T) {
			emitted := make([]uint64, 0, failing)

			err := orderedRange(t.Context(), 0, 500, parallel,
				func(_ context.Context, account uint64) (uint64, error) {
					switch account {
					case failing:
						// The earlier failure is reported even when it comes last.
						time.Sleep(5 * time.Millisecond)

						return 0, errFirst
					case failing + 3:
						return 0, errLater
					default:
						return account, nil
					}
				},
				func(account uint64, _ uint64) error {
					emitted = append(emitted, account)

					return nil
				})
			require.ErrorIs(t, err, errFirst)

			// Everything before the failing account was emitted, nothing after it.
			require.Len(t, emitted, failing)

			for i, account := range emitted {
				assert.Equal(t, uint64(i), account)
			}

			requireNoGoroutineLeak(t)
		})
	}
}

func TestOrderedRangeEmitError(t *testing.T) {
	errEmit := errors.New("stdout is closed")

	for _, parallel := range []int{1, 8} {
		t.Run(fmt.Sprintf("parallel-%d", parallel), func(t *testing.T) {
			emits := 0

			err := orderedRange(t.Context(), 0, 1000, parallel,
				func(_ context.Context, account uint64) (uint64, error) {
					return account, nil
				},
				func(account uint64, _ uint64) error {
					emits++

					if account == 5 {
						return errEmit
					}

					return nil
				})
			require.ErrorIs(t, err, errEmit)
			assert.Equal(t, 6, emits)
			requireNoGoroutineLeak(t)
		})
	}
}

func TestOrderedRangeCancellation(t *testing.T) {
	t.Run("cancelled before the start", func(t *testing.T) {
		err := orderedRange(cancelledContext(t), 0, 10, 4,
			func(context.Context, uint64) (int, error) {
				assert.Fail(t, "work must not run")

				return 0, nil
			},
			func(uint64, int) error {
				assert.Fail(t, "emit must not run")

				return nil
			})
		require.ErrorIs(t, err, context.Canceled)
		requireNoGoroutineLeak(t)
	})

	t.Run("cancelled while emitting", func(t *testing.T) {
		for _, parallel := range []int{1, 8, 64} {
			ctx, cancel := context.WithCancel(t.Context())
			emits := 0

			err := orderedRange(ctx, 0, 100000, parallel,
				func(_ context.Context, account uint64) (uint64, error) {
					return account, nil
				},
				func(account uint64, _ uint64) error {
					emits++

					if account == 10 {
						cancel()
					}

					return nil
				})
			require.ErrorIs(t, err, context.Canceled, "parallel %d", parallel)
			// Nothing is emitted once the context is done.
			assert.Equal(t, 11, emits, "parallel %d", parallel)
			requireNoGoroutineLeak(t)
		}
	})

	t.Run("cancelled while every worker is busy", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())

		var started atomic.Int64

		done := make(chan error, 1)

		go func() {
			done <- orderedRange(ctx, 0, 1000, 4,
				func(ctx context.Context, _ uint64) (int, error) {
					started.Add(1)
					<-ctx.Done()

					return 0, ctx.Err()
				},
				func(uint64, int) error {
					assert.Fail(t, "emit must not run")

					return nil
				})
		}()

		require.Eventually(t, func() bool { return started.Load() == 4 },
			5*time.Second, time.Millisecond)

		// What requireNoGoroutineLeak looks for is there while the workers run.
		buf := make([]byte, 1<<20)
		require.Contains(t, string(buf[:runtime.Stack(buf, true)]), "cli.orderedRange")

		cancel()

		select {
		case err := <-done:
			require.ErrorIs(t, err, context.Canceled)
		case <-time.After(10 * time.Second):
			require.Fail(t, "orderedRange did not return after the cancellation")
		}

		assert.Equal(t, int64(4), started.Load())
		requireNoGoroutineLeak(t)
	})

	t.Run("deadline", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 20*time.Millisecond)
		defer cancel()

		err := orderedRange(ctx, 0, 1000, 2,
			func(ctx context.Context, _ uint64) (int, error) {
				<-ctx.Done()

				return 0, nil
			},
			func(uint64, int) error { return nil })
		require.ErrorIs(t, err, context.DeadlineExceeded)
	})
}

func TestOrderedRangeEmptyRange(t *testing.T) {
	cases := []struct {
		name     string
		min, max uint64
	}{
		{name: "zero", min: 0, max: 0},
		{name: "equal", min: 7, max: 7},
		{name: "reversed", min: 8, max: 7},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := orderedRange(t.Context(), c.min, c.max, 4,
				func(context.Context, uint64) (int, error) {
					assert.Fail(t, "work must not run")

					return 0, nil
				},
				func(uint64, int) error {
					assert.Fail(t, "emit must not run")

					return nil
				})
			require.NoError(t, err)
			requireNoGoroutineLeak(t)
		})
	}
}

func TestOrderedRangeInvalidParallel(t *testing.T) {
	for _, parallel := range []int{0, -1} {
		err := orderedRange(t.Context(), 0, 10, parallel,
			func(context.Context, uint64) (int, error) { return 0, nil },
			func(uint64, int) error { return nil })
		require.EqualError(t, err, fmt.Sprintf("invalid max-parallel %d", parallel))
	}
}

// TestOrderedRangeLookAhead holds back the first account and checks that no more than
// 4*parallel accounts are computed until it is emitted. It takes a second worker to run
// ahead of the one that is held back.
func TestOrderedRangeLookAhead(t *testing.T) {
	for _, parallel := range []int{2, 3, 8} {
		t.Run(fmt.Sprintf("parallel-%d", parallel), func(t *testing.T) {
			const first = 100

			window := int64(lookAheadFactor * parallel)

			var started, emitted, maxAhead atomic.Int64

			release := make(chan struct{})
			done := make(chan error, 1)

			go func() {
				done <- orderedRange(t.Context(), first, first+1000, parallel,
					func(_ context.Context, account uint64) (uint64, error) {
						started.Add(1)

						// How far this account is ahead of the next one to emit.
						ahead := int64(account-first) - emitted.Load()

						for {
							seen := maxAhead.Load()
							if ahead <= seen || maxAhead.CompareAndSwap(seen, ahead) {
								break
							}
						}

						if account == first {
							<-release
						}

						return account, nil
					},
					func(uint64, uint64) error {
						emitted.Add(1)

						return nil
					})
			}()

			// Workers run ahead until the window is full, then they wait.
			require.Eventually(t, func() bool { return started.Load() == window },
				5*time.Second, time.Millisecond)
			time.Sleep(50 * time.Millisecond)
			assert.Equal(t, window, started.Load())
			assert.Zero(t, emitted.Load())

			close(release)

			select {
			case err := <-done:
				require.NoError(t, err)
			case <-time.After(30 * time.Second):
				require.Fail(t, "orderedRange did not finish")
			}

			assert.Equal(t, int64(1000), emitted.Load())
			assert.Equal(t, int64(1000), started.Load())
			assert.Less(t, maxAhead.Load(), window)
		})
	}
}
