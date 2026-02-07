# Parler-TTS: Detailed Implementation Diagram

This diagram visualizes the "bits and bytes" of the Parler-TTS architecture, including the text encoding, the multi-stage transformer decoder, and the unique delayed pattern masking mechanism.

```mermaid
graph TB
    subgraph "1. Input & Encoding Stage"
        TD["Text Description<br/>(e.g., 'Male, high pitch')"] --> T5E["T5-Large Encoder<br/>(Frozen)"]
        TP["Text Prompt<br/>(The transcript)"] --> TPE["Embedding Layer"]
        
        T5E --> |"Encoder Hidden States<br/>(bsz, L_text, 1024)"| CrossAttn
        TPE --> |"Prompt Embeds"| DecInput
    end

    subgraph "2. Transformer Decoder Layer (Repeated N times)"
        direction TB
        DecInput --> LN1["Layer Norm"]
        LN1 --> SelfAttn["Self-Attention Block<br/>(Audio-to-Audio)"]
        
        subgraph "Self-Attention Detail"
            direction LR
            SA_Q["Query"]
            SA_K["Key"]
            SA_V["Value"]
            RoPE["RoPE<br/>(Rotary Pos Embeds)"]
            RoPE -.-> SA_Q
            RoPE -.-> SA_K
            GQA["GQA/MQA<br/>(Grouped Query)"]
            SA_K --> GQA
            SA_V --> GQA
        end
        
        SelfAttn --> LN2["Layer Norm"]
        
        subgraph "Cross-Attention Detail"
            direction LR
            CrossAttn["Cross-Attention Block<br/>(Text-to-Audio)"]
            CA_Q["Query (from Audio)"]
            CA_KV["K/V (from T5)"]
        end
        
        LN2 --> CrossAttn
        CrossAttn --> LN3["Layer Norm"]
        LN3 --> FFN["FFN Block<br/>(GELU, 4x Expansion)"]
        FFN --> DecOutput["Layer Hidden States"]
    end

    subgraph "3. Output & Pattern Masking"
        DecOutput --> Heads["Linear Heads<br/>(8 Parallel Heads)"]
        Heads --> |"Logits"| Sample["Sampling / Greedy"]
        
        subgraph "Delayed Pattern Masking (Staircase)"
            direction TB
            S1["Step T: Pred C1"]
            S2["Step T: Pred C2 (delay 1)"]
            S3["Step T: Pred C3 (delay 2)"]
            DPM["Apply Mask<br/>(build_delay_pattern_mask)"]
        end
        
        Sample --> DPM
        DPM --> |"Audio Codes<br/>(bsz, num_codebooks, seq_len)"| DAC_Dec
    end

    subgraph "4. Waveform Synthesis"
        DAC_Dec["DAC Decoder<br/>(Descript Audio Codec)"] --> Wave["Audio Waveform<br/>(44.1 kHz)"]
    end

    %% Connections
    DecOutput -.-> |"Autoregressive Loop"| DecInput
    Wave --> |"Output"| Final((Play Audio))

    %% Styling
    style TD fill:#f9f,stroke:#333
    style TP fill:#f9f,stroke:#333
    style Wave fill:#9f9,stroke:#333
    style DPM fill:#f96,stroke:#333
    style T5E fill:#69f,stroke:#333
    style DAC_Dec fill:#69f,stroke:#333
```

### Key Technical Details Shown:
1.  **Dual Conditioning**: The diagram shows how **Text Descriptions** go through T5 for cross-attention, while **Text Prompts** are embedded and concatenated for initial decoder context.
2.  **Decoder Block**: Highlights the triple-block structure (Self-Attn $\to$ Cross-Attn $\to$ FFN) inside each transformer layer.
3.  **Attention Optimizations**: Notes the use of **RoPE** (Rotary Positional Embeddings) and **GQA/MQA** (Grouped/Multi Query Attention) for efficient inference.
4.  **The Delayed Pattern**: Visualizes how the model manages 8 codebooks simultaneously using the "Step T" staggered prediction logic.
5.  **DAC Integration**: Shows the final step where discrete codes are converted back to high-fidelity 44.1kHz audio.
