import torch
import torch.nn as nn
import math
import torch.nn.functional as F

#Creates a Embedding table of the whole vocabulary
class InputEmbedding(nn.Module):

    def __init__(self,vocab_size:int,d_model:int):
        super().__init__()
        self.d_model=d_model
        self.vocab_size=vocab_size
        self.embedding=nn.Embedding(vocab_size,d_model)

    def forward(self,x):
        return self.embedding(x)*math.sqrt(self.d_model)

#Creates a positional Embedding Table for context length(Seq_len)
class PositionalEmbedding(nn.Module):

    def __init__(self, d_model:int,seq_len:int,dropout:float):
        super().__init__()
        self.d_model=d_model
        self.seq_len=seq_len #seq_len is context length of the transformer
        self.dropout=nn.Dropout(dropout)

        #create a matrix of shape(seq_len,d_model)
        pe=torch.zeros(self.seq_len,self.d_model)
        # create a vector of shape(seq_len,1)
        pos=torch.arange(0,seq_len,dtype=torch.float).unsqueeze(1)
        div_term=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))
        # Apply the sin and cos
        pe[:,0::2]=torch.sin(pos*div_term)
        pe[:,1::2]=torch.cos(pos*div_term)

        pe=pe.unsqueeze(0)

        self.register_buffer('pe',pe)

    def forward(self,x):
        x=x+(self.pe[:,:x.shape[1],:]).requires_grad_(False)
        return self.dropout(x)

# Applies Normalization across each vector separately
class LayerNormalization(nn.Module):

    def __init__(self, ep:float=10**-6):
        super().__init__()
        self.ep=ep
        self.alpha=nn.Parameter(torch.ones(1))
        self.bias=nn.Parameter(torch.zeros(1))

    def forward(self,x):
        mean=x.mean(dim=-1,keepdim=True)
        std=x.mean(dim=-1,keepdim=True)
        beta=(x-mean)/(std*self.ep)
        return self.alpha*beta+self.bias

#This layer takes input expands it to 4 times then projects it back
class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model:int,dropout:float,):
        super().__init__()
        self.d_model=d_model
        self.dropout=nn.Dropout(dropout)
        self.ln1=nn.Linear(self.d_model,self.d_model*4)
        self.ln2=nn.Linear(self.d_model*4,self.d_model)

    def forward(self,x):
        return self.ln2(self.dropout(torch.relu(self.ln1(x)))) 

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model:int,h:int,dropout:float)->None:
        super().__init__()
        self.d_model=d_model
        self.h=h #num of heads 
        self.dropout=nn.Dropout(dropout)
        assert d_model%h==0,"D_model is not divisble by h"

        self.d_k=d_model//h #head_size
        self.w_q=nn.Linear(d_model,d_model) 
        self.w_k=nn.Linear(d_model,d_model)
        self.w_v=nn.Linear(d_model,d_model)

        self.w_o=nn.Linear(h*self.d_k,d_model)

    @staticmethod
    def attention(query,key,value,mask,dropout:nn.Dropout):
        d_k=query.shape[-1]
        attention_scores=(query@key.transpose(-1,-2))*d_k**-0.5 #-->(B,H,seq_len,seq_len)
        if mask is not None:
            attention_scores.masked_fill(mask==0,float("-inf"))

        attention_scores=torch.softmax(attention_scores,dim=-1)

        if dropout is not None:
            attention_scores=dropout(attention_scores)

        return (attention_scores@value),attention_scores # --->(B,H,Seq_len,d_k)

    def forward(self,q,k,v,mask):
        query=self.w_q(q)
        key=self.w_k(k)
        value=self.w_v(v)

        # (B,Sq_len,d_model)--view-->(B,Sq_len,h,d_k)--T-->(B,h,Sq_len,d_k)
        query=query.view(query.shape[0],query.shape[1],self.h,self.d_k).transpose(1,2)
        key=key.view(key.shape[0],key.shape[1],self.h,self.d_k).transpose(1,2)
        value=value.view(value.shape[0],value.shape[1],self.h,self.d_k).transpose(1,2)

        x,self.attention_scores=MultiHeadAttention.attention(query,key,value,mask,self.dropout)

        x=x.transpose(1,2) # We want shape(B,Sq_len,h,d_k) back for concatenation

        x=x.reshape(x.shape[0],x.shape[1],self.h*self.d_k)

        return self.w_o(x)

#It takes input and sublayer and applies layernorm,sublayer on the input then adds the input back    
class ResidualConnections(nn.Module):
    def __init__(self, dropout:float)->None:
        super().__init__()
        self.dropout=nn.Dropout(dropout)
        self.norm=LayerNormalization()

    def forward(self,x,sublayer):
        return x+self.dropout(sublayer(self.norm(x)))

#This class Consists of 2 Residual Connection of Self Attention and FFrwd following the encoder Block
class EncoderBlock(nn.Module):
    def __init__(self, selfattentionblock:MultiHeadAttention,FeedForwardNet:FeedForwardNetwork,dropout:float):
        super().__init__()
        self.selfattentionblock=selfattentionblock
        self.FeedforwardBlock=FeedForwardNet
        self.residualconnections=nn.ModuleList([ResidualConnections(dropout) for _ in range(2)])

    def forward(self,x,src_mask):
        x=self.residualconnections[0](x,lambda x:self.selfattentionblock(x,x,x,src_mask))
        return self.residualconnections[1](x,self.FeedforwardBlock)

# This layer Performs Encoder operations on an input Nx times
class Encoder(nn.Module):
    def __init__(self, layers:nn.ModuleList):
        super().__init__()
        self.layers=layers
        self.norm=LayerNormalization()

    def forward(self,x,mask): #mask:src_mask source refers to encoder which process source lang
        for layer in self.layers:
            x=layer(x,mask)
        return self.norm(x)

#This class Consists of 3 Residual Connection of Self Attention, Cross Attention and FFrwd following the Decoder Block
class DecoderBlock(nn.Module):
    def __init__(self, maskedselfattentionblock:MultiHeadAttention,selfattentionblock:MultiHeadAttention,FeedForwardNet:FeedForwardNetwork,dropout:float):
        super().__init__()
        self.selfattentionblock=maskedselfattentionblock
        self.crossattentionblock=selfattentionblock
        self.FeedForwardNet=FeedForwardNet
        self.ResidualConnection=nn.ModuleList(ResidualConnections(dropout) for _ in range(3))

    # tgt_mask tgt:targer refers to decoder which process target lang
    def forward(self,x,encoder_output,src_mask,tgt_mask):
        x=self.ResidualConnection[0](x,lambda x: self.selfattentionblock(x,x,x,tgt_mask))
        x=self.ResidualConnection[1](x,lambda x: self.crossattentionblock(x,encoder_output,encoder_output,src_mask)) 
        x=self.ResidualConnection[2](x,self.FeedForwardNet)
        return x  

# This layer Performs Decoder operations on an input Nx times
class Decoder(nn.Module):
    def __init__(self, layers:nn.ModuleList):
        super().__init__()
        self.layers=layers
        self.norm=LayerNormalization()

    def forward(self,x,encoder_output,src_mask,tgt_mask):
        for layer in self.layers:
            x=layer(x,encoder_output,src_mask,tgt_mask)
        return self.norm(x)

#Projects the Final Output of Decoder from (B,Seq_len,d_model)---->(B,Seq_len,vocab_size)
#Also applies the log sofmax
class ProjectionLayer(nn.Module):
    def __init__(self, d_model:int,vocab_size:int):
        super().__init__()
        self.d_model=d_model
        self.vocab_size=vocab_size
        self.proj=nn.Linear(d_model,vocab_size)

    def forward(self,x):
        return torch.log_softmax(self.proj(x),dim=-1)

class Transformer(nn.Module):
    def __init__(self, src_embed:InputEmbedding, tgt_embed:InputEmbedding, src_pos:PositionalEmbedding, tgt_pos:PositionalEmbedding, encoder:Encoder, decoder:Decoder,projection_layer:ProjectionLayer):
        super().__init__()
        self.src_embed=src_embed
        self.tgt_embed=tgt_embed
        self.src_pos=src_pos
        self.tgt_pos=tgt_pos
        self.encoder=encoder
        self.decoder=decoder
        self.projection_layer=projection_layer

    def encode(self,src,src_mask):
        src=self.src_embed(src)
        src=self.src_pos(src)
        return self.encoder(src,src_mask)

    def decode(self,tgt,src_mask,tgt_mask,encoder_output):
        tgt=self.tgt_embed(tgt)
        tgt=self.tgt_pos(tgt)
        return self.decoder(tgt,encoder_output,src_mask,tgt_mask)

    def project(self,x):
        return self.projection_layer(x)

# Function Given a set of hyperparameters builds a transformer for us
# src & tgt vocab_size used for embedding
# src & tgt seq_len used for pos embed. Same here but can be diff
# N is Nx of Encoder and Decoder
# h is num_of_heads
# d_model is n_emb
def build_transformer(src_vocab_size:int ,tgt_vocab_size:int, src_seq_len:int, tgt_seq_len:int, d_model:int=216,N:int=3,h:int=4,dropout:float=0.1): # Using less embeddings, heads and layers due to on CPU.
    src_embedding=InputEmbedding(src_vocab_size,d_model)
    tgt_embedding=InputEmbedding(tgt_vocab_size,d_model)

    src_pos=PositionalEmbedding(d_model,src_seq_len,dropout)
    tgt_pos=PositionalEmbedding(d_model,tgt_seq_len,dropout)

    encoder_blocks=[]
    for _ in range(N):
        selfattention=MultiHeadAttention(d_model,h,dropout)
        FeedForwardNet=FeedForwardNetwork(d_model,dropout)
        encoder=EncoderBlock(selfattention,FeedForwardNet,dropout)
        encoder_blocks.append(encoder)

    Decoder_blocks=[]
    for _ in range(N):
        maskedselfattention=MultiHeadAttention(d_model,h,dropout)
        crossattention=MultiHeadAttention(d_model,h,dropout)
        FeedForwardNet=FeedForwardNetwork(d_model,dropout)
        decoder=DecoderBlock(maskedselfattention,crossattention,FeedForwardNet,dropout)
        Decoder_blocks.append(decoder)

    encoder=Encoder(nn.ModuleList(encoder_blocks))
    decoder=Decoder(nn.ModuleList(Decoder_blocks))
    
    Projection_layer=ProjectionLayer(d_model,tgt_vocab_size)

    Transformer_=Transformer(src_embedding,tgt_embedding,src_pos,tgt_pos,encoder,decoder,Projection_layer)

    for p in Transformer_.parameters():
        if p.dim()>1:
            nn.init.xavier_uniform_(p)

    return Transformer_
