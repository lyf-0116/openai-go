package openai

import (
	"context"
	"errors"
	"io"
	"path/filepath"
	"sync"

	"github.com/openai/openai-go/v4/option"
)

// Create a vector store file batch and polls the API until the task is complete.
// Pass 0 for pollIntervalMs to enable default polling interval.
func (r *VectorStoreFileBatchService) NewAndPoll(ctx context.Context, vectorStoreId string, body VectorStoreFileBatchNewParams, pollIntervalMs int, opts ...option.RequestOption) (res *VectorStoreFileBatch, err error) {
	return newVectorStoreFileBatchAndPoll(r, ctx, vectorStoreId, body, pollIntervalMs, opts...)
}

// Uploads the given files concurrently and then creates a vector store file batch.
//
// If you've already uploaded certain files that you want to include in this batch
// then you can pass their IDs through the file_ids argument.
//
// Pass 0 for pollIntervalMs to enable default polling interval.
//
// Each input file owns a fixed slot at its input index; a worker publishes the
// uploaded ID into that slot only, so the batch file_ids follow the input order
// regardless of upload completion order. A failed upload empties just its own
// slot: sibling uploads are not canceled and successful slots are retained. The
// batch is assembled from the caller-supplied IDs followed by the non-empty
// slots in index order. If one or more uploads fail, the batch for the files
// that did upload is still created and polled, and the returned error joins the
// upload failures so the missing documents can be retried individually.
func (r *VectorStoreFileBatchService) UploadAndPoll(ctx context.Context, vectorStoreID string, files []FileNewParams, fileIDs []string, pollIntervalMs int, opts ...option.RequestOption) (*VectorStoreFileBatch, error) {
	return uploadVectorStoreFileBatchAndPoll(r, ctx, vectorStoreID, files, fileIDs, pollIntervalMs, opts...)
}

const defaultVectorStoreFileBatchUploadConcurrency = 16

func newVectorStoreFileBatchAndPoll(r *VectorStoreFileBatchService, ctx context.Context, vectorStoreId string, body VectorStoreFileBatchNewParams, pollIntervalMs int, opts ...option.RequestOption) (res *VectorStoreFileBatch, err error) {
	batch, err := r.New(ctx, vectorStoreId, body, opts...)
	if err != nil {
		return nil, err
	}
	return r.PollStatus(ctx, vectorStoreId, batch.ID, pollIntervalMs, opts...)
}

func uploadVectorStoreFileBatchAndPoll(r *VectorStoreFileBatchService, ctx context.Context, vectorStoreID string, files []FileNewParams, fileIDs []string, pollIntervalMs int, opts ...option.RequestOption) (*VectorStoreFileBatch, error) {
	maxConcurrency := r.MaxUploadConcurrency
	if maxConcurrency < 0 {
		return nil, errors.New("vector store file batch: MaxUploadConcurrency must not be negative")
	}
	if maxConcurrency == 0 {
		maxConcurrency = defaultVectorStoreFileBatchUploadConcurrency
	}
	if len(files) <= 0 {
		return nil, errors.New("No `files` provided to process. If you've already uploaded files you should use `.NewAndPoll()` instead")
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	filesService := NewFileService(r.Options...)

	// One fixed-length slot per input index. Workers write only the slot they
	// claimed, so collecting results never depends on completion order and a
	// failed index rolls back only its own slot (it stays empty).
	uploadedFileIDs := make([]string, len(files))

	var (
		wg           sync.WaitGroup
		claimMu      sync.Mutex
		nextIndex    int
		errorMu      sync.Mutex
		uploadErrors []error
	)

	// Bound active uploads, including multipart bodies buffered for retries.
	for range min(maxConcurrency, len(files)) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				claimMu.Lock()
				if nextIndex == len(files) || ctx.Err() != nil {
					claimMu.Unlock()
					return
				}
				index := nextIndex
				file := files[index]
				nextIndex++
				claimMu.Unlock()
				if file.File != nil {
					file.File = vectorBatchReader{ctx: ctx, Reader: file.File}
				}
				fileObj, err := filesService.New(ctx, file, opts...)
				if err != nil {
					errorMu.Lock()
					uploadErrors = append(uploadErrors, err)
					errorMu.Unlock()
					// Keep claiming the remaining indices: one failed file rolls
					// back only its own slot and must not shrink the pool.
					continue
				}
				uploadedFileIDs[index] = fileObj.ID
			}
		}()
	}

	wg.Wait()

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	// Preserve the caller-supplied IDs first, then walk the slots in input
	// order. Empty slots are failed uploads and are skipped; every successful
	// document keeps its positional mapping.
	batchFileIDs := make([]string, 0, len(fileIDs)+len(uploadedFileIDs))
	batchFileIDs = append(batchFileIDs, fileIDs...)
	for _, id := range uploadedFileIDs {
		if id != "" {
			batchFileIDs = append(batchFileIDs, id)
		}
	}

	var uploadErr error
	if len(uploadErrors) > 0 {
		uploadErr = errors.Join(uploadErrors...)
	}
	if len(batchFileIDs) == 0 {
		return nil, uploadErr
	}

	batch, pollErr := r.NewAndPoll(ctx, vectorStoreID, VectorStoreFileBatchNewParams{
		FileIDs: batchFileIDs,
	}, pollIntervalMs, opts...)
	if uploadErr != nil {
		return batch, errors.Join(uploadErr, pollErr)
	}
	return batch, pollErr
}

// Check cancellation between reads without taking ownership of caller readers.
// An already-blocked Read still needs to be released by its owner.
type vectorBatchReader struct {
	ctx context.Context
	io.Reader
}

func (r vectorBatchReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	return r.Reader.Read(p)
}

func (r vectorBatchReader) Filename() string {
	if named, ok := r.Reader.(interface{ Filename() string }); ok {
		return named.Filename()
	}
	if named, ok := r.Reader.(interface{ Name() string }); ok {
		return filepath.Base(named.Name())
	}
	return "anonymous_file"
}

func (r vectorBatchReader) ContentType() string {
	if typed, ok := r.Reader.(interface{ ContentType() string }); ok {
		return typed.ContentType()
	}
	return "application/octet-stream"
}
