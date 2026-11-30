# models/fds/temporal.py

# Import einops for flexible tensor rearrangement (e.g., flattening)
from einops import rearrange
# Import the MaskedAutoencoderViT model, which will be used as a spatial backbone
from models.mae.vit import MaskedAutoencoderViT
# Import partial to preset arguments for functions (like nn.LayerNorm)
from functools import partial

import torch
import torch.nn as nn

# Import standard building blocks for Vision Transformers from the timm library
from timm.models.vision_transformer import PatchEmbed, Block
# Import a custom function to create 1D sinusoidal positional embeddings
from models.fds.components import get_1d_sincos_pos_embed_from_grid_torch

class LandsatNlTemporal(nn.Module):
    """
    Temporal Transformer model for FDS prediction using Landsat and Nightlights data.

    This model employs a hierarchical structure:
    1.  **Spatial Encoder:** A pre-trained Vision Transformer (ViT), like MAE,
        encodes each individual Landsat image (frame) into a [CLS] token embedding.
        Nightlight images are encoded using a simple linear layer.
    2.  **Temporal Transformer:** A second Transformer model reads the *sequence*
        of these image embeddings (plus a special query token) to understand
        temporal patterns and make a final prediction.
    """
    def __init__(self, backbone: MaskedAutoencoderViT, embed_dim=768, 
                 depth=12, num_heads=12, mlp_ratio=4, num_outputs=1,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), 
                 dropout_rate=0.5): #   Add dropout_rate parameter
        """
        Initializes the components of the temporal model.

        Args:
            backbone (MaskedAutoencoderViT): The pre-trained spatial feature extractor.
            embed_dim (int): The dimensionality of all embeddings (token size).
            depth (int): Number of layers in the temporal transformer.
            num_heads (int): Number of attention heads in the temporal transformer.
            mlp_ratio (float): Ratio to determine the size of the MLP in transformer blocks.
            num_outputs (int): The number of output values for the final prediction (e.g., 1 for regression).
            norm_layer (nn.Module): The normalization layer to use.
            dropout_rate (float): The dropout probability.
        """
        super().__init__()
        
        # Store the pre-trained backbone (e.g., MAE)
        self.backbone = backbone
        # We only need the encoder part of the backbone to get image features
        self.spatial_encoder = self.backbone.forward_encoder

        #   Pass dropout_rate to the encoder layer 
        # Define the settings for a single layer of the *temporal* transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=int(embed_dim * mlp_ratio), # Size of the feed-forward network
            batch_first=True,  # Expects input as (Batch, Sequence, Features)
            dtype=torch.float32,
            dropout=dropout_rate, 
            #activation='gelu' # Activation function (commented out)    
        )
        
        # Stack multiple encoder layers to create the full temporal transformer
        
        self.ts_transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth, norm=norm_layer(embed_dim),
                                                    enable_nested_tensor=False)
        
        # Final normalization layer applied after the temporal transformer
        self.norm = norm_layer(embed_dim)
        
        # Final fully-connected layer to map the processed token to the output prediction
        self.mlp_head = nn.Linear(embed_dim, num_outputs)
       
        self.fusion_head = None
        
        # A learnable parameter that acts as the "query" token.
        # This token is placed at the start of the sequence, and the temporal
        # transformer will aggregate all relevant information into it.
        self.cls_token = nn.Parameter(torch.zeros(1, embed_dim))
        
        self.embed_dim = embed_dim

        #  Nightlights (NL) Embeddings 
        nl_img_size = 7*7  # Nightlight images are small (7x7)
        # A linear layer to project the flattened 7x7 NL image to the embed_dim
        self.nl_embed = nn.Linear(nl_img_size, embed_dim, bias=True)
        # A normalization layer for the NL embeddings
        self.nl_norm = norm_layer(embed_dim)

        #   Define dropout layers 
        # Dropout for the combined content + time embeddings
        self.embed_dropout = nn.Dropout(dropout_rate)
        # Dropout applied just before the final prediction head
        self.head_dropout = nn.Dropout(dropout_rate)

        #  Time Embedding Dimensionality Setup 
        # We need to split the embed_dim into 3 parts for year, month, and "hour"
        # This logic ensures the dimensions are divisible by 2 for sinusoidal embeddings
        if (embed_dim // 3) % 2 == 0:
            self.year_embed_dim = embed_dim // 3
            self.month_embed_dim = embed_dim // 3
        else:
            # Add 1 to make it even if it's odd
            self.year_embed_dim = embed_dim // 3 + 1
            self.month_embed_dim = embed_dim // 3 + 1
        # The "hour" dimension takes up the remaining part of the embedding
        self.hour_embed_dim = self.embed_dim - self.year_embed_dim - self.month_embed_dim

        # Initialize the weights of the temporal transformer
        self.initialize_weights()

    def initialize_weights(self):
        """Initializes the weights of the model components."""
        # Initialize the CLS/query token with small random values
        torch.nn.init.normal_(self.cls_token, std=.02)
        # Apply the custom _init_weights function to all modules in the temporal transformer
        self.ts_transformer.apply(self._init_weights)

    def _init_weights(self, m):
        """Helper function to initialize weights for Linear and LayerNorm layers."""
        if isinstance(m, nn.Linear):
            # Use Xavier uniform initialization for linear layers
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                # Initialize biases to zero
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            # Initialize LayerNorm biases to zero and weights to one
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_landsat_embeddings(self, landsat_frames, n_landsat_frames, mask_ratio=0.75):
        """
        Encodes all Landsat frames using the spatial backbone.

        Args:
            landsat_frames (list[torch.Tensor]): A list of tensors. Each tensor
                is a sequence of frames for one sample, e.g., (T_i, C, H, W).
            n_landsat_frames (list[int]): A list of the number of frames (T_i) for each sample.
            mask_ratio (float): Masking ratio (if any) for the spatial encoder (e.g., for MAE).

        Returns:
            torch.Tensor: A flat tensor of all [CLS] token embeddings, shape (Total_Landsat_Frames, D).
        """
        # "Flatten" the batch: Concatenate all frame tensors from the list into
        # one large batch (B*T, C, H, W) for efficient processing.
        landsat_frames = torch.cat(landsat_frames, 0)
        
        # Pass the large batch through the spatial encoder (MAE backbone)
        # We only care about the first output (the sequence of token embeddings)
        landsat_embeddings_with_patch_emb, *_ = self.spatial_encoder(landsat_frames, mask_ratio)
        
        # Now, we extract just the [CLS] token (at index 0) from each frame's output
        i = 0
        landsat_embeddings = []
        for n in n_landsat_frames:
            # Get the embeddings for the 'n' frames belonging to the current sample
            # and select only the [CLS] token ([..., 0])
            landsat_embeddings.append(landsat_embeddings_with_patch_emb[i:i+n, 0])
            i += n
            
        # Concatenate all the extracted [CLS] tokens into one flat tensor
        return torch.cat(landsat_embeddings, dim=0).float() # Ensure float32

    def get_nl_embeddings(self, nl_frames):
        """
        Encodes all Nightlight (NL) frames using a linear projection.

        Args:
            nl_frames (list[torch.Tensor]): List of NL frame tensors, e.g., (T_j, H, W).

        Returns:
            torch.Tensor: A flat tensor of all NL embeddings, shape (Total_NL_Frames, D).
        """
        # "Flatten" the batch, just like with Landsat
        nl_frames = torch.cat(nl_frames, 0)
        
        # Handle the case where there are no nightlight frames
        if nl_frames.size(0) == 0:
            return torch.zeros(0, self.embed_dim, device=nl_frames.device).float()
            
        # Flatten the spatial dimensions (H, W) -> (H*W)
        nl_frames = rearrange(nl_frames, 'BT H W -> BT (H W)')
        # Project the flattened frames to the embedding dimension
        nl_embeddings = self.nl_embed(nl_frames)
        # Apply normalization
        nl_embeddings = self.nl_norm(nl_embeddings)
        return nl_embeddings.float()

    def get_target_embeddings(self, B, tau=None):
        """
        Creates the learnable query token(s) for the batch.

        Args:
            B (int): The batch size.
            tau (torch.Tensor, optional): A tensor of target timestamps.

        Returns:
            torch.Tensor: The query/target embeddings, shape (B, D).
        """
        # Start by creating B copies of the learnable cls_token
        target_embeddings = self.cls_token.expand(B, -1)
        
        # If no target time is provided, just return the base token
        if tau is None:
            return target_embeddings.float()
            
        # If target time 'tau' is provided, create a sinusoidal time embedding for it
        tau_embeddings = get_1d_sincos_pos_embed_from_grid_torch(self.embed_dim, tau.float()).float()
        
        # Add the time embedding to the query token
        # This "primes" the query token with information about *what* it's looking for
        return (target_embeddings + tau_embeddings).float()

    def get_time_embeddings(self, B, landsat_time_stamps, nl_time_stamps):
        """
        Generates sinusoidal time embeddings for all tokens in the sequence.

        Args:
            B (int): Batch size.
            landsat_time_stamps (list[torch.Tensor]): List of (T_i, 3) tensors [year, month, hour].
            nl_time_stamps (list[torch.Tensor]): List of (T_j, 3) tensors [year, month, hour].

        Returns:
            torch.Tensor: A flat tensor of time embeddings, shape (Total_Tokens, D).
        """
        # "Flatten" all timestamp tensors into one big tensor (Total_Frames, 3)
        time_stamps = torch.cat([*landsat_time_stamps, *nl_time_stamps], dim=0)
        
        # Create separate sinusoidal embeddings for each time component
        ts_embed = torch.cat([
            get_1d_sincos_pos_embed_from_grid_torch(self.year_embed_dim, time_stamps[:, 0].float()),
            get_1d_sincos_pos_embed_from_grid_torch(self.month_embed_dim, time_stamps[:, 1].float()),
            get_1d_sincos_pos_embed_from_grid_torch(self.hour_embed_dim, time_stamps[:, 2].float())
        ], dim=1).float() # Concatenate them to form the full (Total_Frames, D) embedding
        
        # Create zero-embeddings for the B target/query tokens
        # (They already got their time info in get_target_embeddings)
        target_embed = torch.zeros(B, self.embed_dim, device=ts_embed.device).float()
        
        # Prepend the target embeddings to the frame time embeddings
        # The final tensor now has time info for: [TARGETS, LANDSATS, NLS]
        ts_embed = torch.cat([target_embed, ts_embed]).float()
        return ts_embed

    def split_embeddings(self, embeddings, n_landsat_frames, n_nl_frames, B):
        """
        Converts the flat tensor of embeddings into a padded batch for the transformer.

        This is the reverse of the "flattening" done in get_..._embeddings.
        It takes the flat tensor (Total_Tokens, D) and creates a padded batch
        (B, T_max, D) and a corresponding attention mask (B, T_max).

        Args:
            embeddings (torch.Tensor): Flat tensor of all token embeddings (Targets, Landsat, NL).
            n_landsat_frames (list[int]): List of Landsat frame counts for each sample.
            n_nl_frames (list[int]): List of NL frame counts for each sample.
            B (int): Batch size.

        Returns:
            (torch.Tensor, torch.Tensor): 
            - Padded batch of sequences, shape (B, T_max, D).
            - Padding mask, shape (B, T_max). `True` indicates a padded position.
        """
        # Calculate the true sequence length for each sample in the batch
        # (1 query token + N landsat tokens + M nl tokens)
        sample_input_lengths = [(1 + landsat_n + nl_n) for landsat_n, nl_n in zip(n_landsat_frames, n_nl_frames)]
        # Find the maximum sequence length in this batch
        max_input_len = max(sample_input_lengths)
        
        # Pointers to track our position in the flat `embeddings` tensor
        landsat_i = B  # Landsat embeddings start after the B target embeddings
        nl_i = B + sum(n_landsat_frames) # NL embeddings start after all target and landsat
        
        sample_embeddings = [] # List to hold padded sequences
        pad_masks = []         # List to hold padding masks
        
        for i in range(B):
            # 1. Get the query/target token for this sample
            sample_target = embeddings[i].unsqueeze(0)
            
            # 2. Slice out the Landsat tokens for this sample
            landsat_end = landsat_i + n_landsat_frames[i]
            sample_landsat = embeddings[landsat_i:landsat_end]
            landsat_i = landsat_end # Update pointer
            
            # 3. Slice out the Nightlight tokens for this sample
            nl_end = nl_i + n_nl_frames[i]
            sample_nl = embeddings[nl_i:nl_end]
            nl_i = nl_end # Update pointer
            
            # 4. Concatenate all tokens for this sample
            # Sequence: [TARGET, LANDSAT_1, ..., LANDSAT_N, NL_1, ..., NL_M]
            sample = torch.cat([sample_target, sample_landsat, sample_nl]).float()
            sample_len = len(sample)
            
            # 5. Create padding tensor
            pad = torch.zeros(max_input_len - sample_len, self.embed_dim, device=sample.device).float()
            # Append padding to the sample
            sample = torch.cat([sample, pad])
            
            # 6. Create the padding mask
            pad_mask = torch.zeros(max_input_len, dtype=torch.bool, device=sample.device)
            pad_mask[sample_len:] = True # Mark padded positions as True
            
            sample_embeddings.append(sample)
            pad_masks.append(pad_mask)
            
        # Stack the lists of tensors into a single batch tensor
        sample_embeddings = torch.stack(sample_embeddings).float()
        pad_masks = torch.stack(pad_masks)
        
        return sample_embeddings, pad_masks

    def forward(self, landsat_frames, landsat_time_stamps, nl_frames, nl_time_stamps, tau=None, 
                building_feats=None, mask_ratio=0):
        """
        The main forward pass of the model.
        Updated to handle optional building features fused at the prediction head.

        Args:
            landsat_frames (list): List of (T_i, C, H, W) tensors.
            landsat_time_stamps (list): List of (T_i, 3) tensors.
            nl_frames (list): List of (T_j, H, W) tensors.
            nl_time_stamps (list): List of (T_j, 3) tensors.
            tau (torch.Tensor, optional): Target timestamps, shape (B,).
            building_feats (torch.Tensor, optional): Pooled building geofeatures [Batch, 3].
            mask_ratio (float): Masking ratio for the spatial encoder.

        Returns:
            torch.Tensor: The final prediction, shape (B, num_outputs).
        """
        B = len(landsat_frames) # Batch size
        n_landsat_frames = [len(x) for x in landsat_frames]
        n_nl_frames = [len(x) for x in nl_frames]
        
        #  Get Content Embeddings (Spatial Encoding) 
        # Get (Total_Landsat_Frames, D) tensor of [CLS] tokens
        landsat_embeddings = self.get_landsat_embeddings(landsat_frames, n_landsat_frames, mask_ratio)
        # Get (Total_NL_Frames, D) tensor of NL embeddings
        nl_embeddings = self.get_nl_embeddings(nl_frames)
        # Get (B, D) tensor of query/target tokens
        target_embeddings = self.get_target_embeddings(B, tau)
        
        #  Combine Content and Time Embeddings 
        # Concatenate all content embeddings into a single flat tensor
        # Order: [TARGETS, LANDSATS, NLS]
        embeddings = torch.cat([target_embeddings, landsat_embeddings, nl_embeddings]).float()
        
        # Add the corresponding time embeddings (which have the same order)
        embeddings += self.get_time_embeddings(B, landsat_time_stamps, nl_time_stamps)
        
        #   Apply embedding dropout 
        embeddings = self.embed_dropout(embeddings)
        
        #  Re-batch and Pad 
        # Convert the flat tensor (Total_Tokens, D) into a padded batch (B, T_max, D)
        # and a padding mask (B, T_max)
        sample_embeddings, pad_masks = self.split_embeddings(embeddings, n_landsat_frames, n_nl_frames, B)
        
        # Handle jagged tensors 
        if isinstance(sample_embeddings, list):
            sample_embeddings = torch.nested.nested_tensor(sample_embeddings, layout=torch.jagged).float()
            
        #  Temporal Transformer Encoding 
        # Pass the padded batch and mask through the temporal transformer
        x = self.ts_transformer(sample_embeddings, src_key_padding_mask=pad_masks)
        
        # Apply the final normalization
        x = self.norm(x)
        
        #  Get Final Prediction 
        # Select *only* the first token from each sequence (x[:, 0])
        # This is the processed query/target token that now contains all
        # aggregated temporal information.
        x = x[:, 0] 

        #  Structural Feature Fusion 
        
        out = self.mlp_head(self.head_dropout(x))
        if building_feats is not None and self.fusion_head is not None:
            # x shape: [B, embed_dim], building_feats shape: [B, 3]
            out = out + self.fusion_head(torch.cat([x, building_feats.float()], dim=-1))
        return out