package cli

import (
	"encoding/json"
	"fmt"
	"io"
)

// lineWriter prints JSON values one per line, either bare or as a JSON list with one
// element per line: "[", every value followed by "," except the last, then "]".
type lineWriter struct {
	w          io.Writer
	asJSONList bool
	total      uint64
	written    uint64
}

// newLineWriter creates a writer for total values. In list mode the total decides
// which value is the last one and gets no trailing comma.
func newLineWriter(w io.Writer, asJSONList bool, total uint64) *lineWriter {
	return &lineWriter{
		w:          w,
		asJSONList: asJSONList,
		total:      total,
	}
}

// Write marshals v compactly and prints it on its own line.
func (lw *lineWriter) Write(v any) error {
	if lw.written >= lw.total {
		return fmt.Errorf("cannot write more than the %d announced values", lw.total)
	}

	data, err := json.Marshal(v)
	if err != nil {
		return fmt.Errorf("could not encode output to json: %w", err)
	}

	line := make([]byte, 0, len(data)+4)

	if lw.asJSONList {
		if lw.written == 0 {
			line = append(line, '[', '\n')
		}

		line = append(line, data...)

		if lw.written+1 < lw.total {
			line = append(line, ',')
		}
	} else {
		line = append(line, data...)
	}

	line = append(line, '\n')

	if _, err := lw.w.Write(line); err != nil {
		return fmt.Errorf("failed to write output: %w", err)
	}

	lw.written++

	return nil
}

// Close ends the output after the last value: in list mode it prints the closing "]",
// preceded by "[" if there was no value. It fails if values are missing.
func (lw *lineWriter) Close() error {
	if lw.written != lw.total {
		return fmt.Errorf("wrote %d of %d values", lw.written, lw.total)
	}

	if !lw.asJSONList {
		return nil
	}

	end := "]\n"
	if lw.written == 0 {
		end = "[\n]\n"
	}

	if _, err := io.WriteString(lw.w, end); err != nil {
		return fmt.Errorf("failed to write output: %w", err)
	}

	return nil
}
