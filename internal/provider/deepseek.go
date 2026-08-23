package provider

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/routatic/proxy/internal/client"
	"github.com/routatic/proxy/internal/config"
	"github.com/routatic/proxy/internal/core"
	"github.com/routatic/proxy/internal/transformer"
)

// DeepSeekProvider implements core.Provider for the native DeepSeek API.
//
// DeepSeek exposes an Anthropic-compatible endpoint
// (https://api.deepseek.com/anthropic) that accepts raw Anthropic-format
// requests — tools, thinking, streaming — with full fidelity for Claude Code
// traffic. That is the only wire format used here. anthropic_tools_disabled is
// intentionally not honored: this provider always routes to the Anthropic
// endpoint, which natively understands Anthropic tool payloads.
type DeepSeekProvider struct {
	baseProvider
}

// NewDeepSeekProvider creates a new DeepSeekProvider.
func NewDeepSeekProvider(atomic *config.AtomicConfig) *DeepSeekProvider {
	return &DeepSeekProvider{baseProvider: newBaseProvider(atomic)}
}

// Name returns the provider identifier.
func (p *DeepSeekProvider) Name() string { return "deepseek" }

// Capabilities returns provider-level capabilities.
func (p *DeepSeekProvider) Capabilities() core.ProviderCapabilities {
	return core.ProviderCapabilities{
		SupportsStreaming:  true,
		SupportsTools:      true,
		SupportsThinking:   true,
		SupportsImageInput: false, // DeepSeek API does not support image input
		MaxContextLength:   1_000_000,
		DefaultMaxTokens:   4096,
	}
}

// ModelCapabilities returns per-model capabilities.
func (p *DeepSeekProvider) ModelCapabilities(modelID string) (core.ProviderCapabilities, bool) {
	caps := p.Capabilities()
	if strings.HasPrefix(modelID, "deepseek") {
		caps.MaxContextLength = 1_000_000
	}
	return caps, true
}

// WireFormat returns the wire format for the given model on DeepSeek.
func (p *DeepSeekProvider) WireFormat(model config.ModelConfig) core.WireFormat {
	return core.WireFormatAnthropic
}

// RoundTripName returns the model ID to use in the upstream request.
func (p *DeepSeekProvider) RoundTripName(model config.ModelConfig) string {
	return model.ModelID
}

// StreamIdleTimeout returns the maximum gap between bytes on an active stream.
func (p *DeepSeekProvider) StreamIdleTimeout(model config.ModelConfig) time.Duration {
	const fallback = 5 * time.Minute
	cfg := p.atomic.Get()
	ms := cfg.DeepSeek.StreamTimeoutMs
	if ms <= 0 {
		ms = cfg.DeepSeek.TimeoutMs
	}
	if ms <= 0 {
		return fallback
	}
	return time.Duration(ms) * time.Millisecond
}

// Execute sends a non-streaming request and returns the response.
func (p *DeepSeekProvider) Execute(ctx context.Context, req *core.NormalizedRequest, model config.ModelConfig) (*core.ExecuteResult, error) {
	return p.executeAnthropic(ctx, req, model)
}

// Stream sends a streaming request and returns an io.ReadCloser for SSE events.
func (p *DeepSeekProvider) Stream(ctx context.Context, req *core.NormalizedRequest, model config.ModelConfig) (io.ReadCloser, error) {
	return p.streamAnthropic(ctx, req, model)
}

// deepSeekAPIKeys returns the DeepSeek-specific key pool, falling back to the
// global keys when none are configured (matching the legacy getProviderAPIKeys
// precedence).
func (p *DeepSeekProvider) deepSeekAPIKeys(cfg *config.Config) []string {
	if keys := cfg.DeepSeek.EffectiveAPIKeys(); len(keys) > 0 {
		return keys
	}
	return cfg.EffectiveAPIKeys()
}

// ── Anthropic Messages ────────────────────────────────────────────────

func (p *DeepSeekProvider) executeAnthropic(ctx context.Context, req *core.NormalizedRequest, model config.ModelConfig) (*core.ExecuteResult, error) {
	cfg := p.atomic.Get()
	endpoint := cfg.DeepSeek.AnthropicBaseURL
	apiKey := p.nextAPIKey(p.deepSeekAPIKeys(cfg))

	anthropicReq := transformer.NormalizedToAnthropic(req, model)
	rawBody, err := json.Marshal(anthropicReq)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal anthropic request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(rawBody))
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Authorization", "Bearer "+apiKey)
	httpReq.Header.Set("x-api-key", apiKey)

	start := time.Now()
	resp, err := p.httpClient.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("request failed: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode >= http.StatusBadRequest {
		bodyBytes, _ := io.ReadAll(resp.Body)
		return nil, &client.APIError{StatusCode: resp.StatusCode, Body: string(bodyBytes)}
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("failed to read response: %w", err)
	}

	return &core.ExecuteResult{
		Body:    body,
		ModelID: model.ModelID,
		Latency: time.Since(start),
	}, nil
}

func (p *DeepSeekProvider) streamAnthropic(ctx context.Context, req *core.NormalizedRequest, model config.ModelConfig) (io.ReadCloser, error) {
	cfg := p.atomic.Get()
	endpoint := cfg.DeepSeek.AnthropicBaseURL
	apiKey := p.nextAPIKey(p.deepSeekAPIKeys(cfg))

	anthropicReq := transformer.NormalizedToAnthropic(req, model)
	rawBody, err := json.Marshal(anthropicReq)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal anthropic request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(rawBody))
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Authorization", "Bearer "+apiKey)
	httpReq.Header.Set("x-api-key", apiKey)
	httpReq.Header.Set("Accept", "text/event-stream")

	resp, err := p.httpClient.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("request failed: %w", err)
	}

	if resp.StatusCode >= http.StatusBadRequest {
		bodyBytes, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		return nil, &client.APIError{StatusCode: resp.StatusCode, Body: string(bodyBytes)}
	}

	return resp.Body, nil
}
