import torch
import torch.nn as nn
import math
import torch.nn.functional as F

#Creates a Embedding table of the whole vocabulary
class InputEmbedding(nn.Module):

    def __init__(self, d_model:int, vocab_size:int):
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
        pos[:,0::2]=torch.sin(pos*div_term)
        pos[:,1::2]=torch.cos(pos*div_term)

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

        self.d_k=d_model%h #head_size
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
        query=query.view(query.shape[0],query.shape[1],self.h,self.d_k).Transpose(1,2)
        key=key.view(key.shape[0],key.shape[1],self.h,self.d_k).transpose(1,2)
        value=value.view(value.shape[0],value.shape[1],self.h,self.d_k).Transpose(1,2)

        x,self.attention_scores=MultiHeadAttention.attention(query,key,value,mask,self.dropout)

        x=x.tranpose(1,2) # We want shape(B,Sq_len,h,d_k) back for concatenation

        x=x.view(x.shape[0],x.shape[1],self.h*self.d_k)

        return self.w_o(x)

#It takes input and sublayer and applies layernorm,sublayer on the input then adds the input back    
class ResidualConnections(nn.Module):
    def __init__(self, dropout:float)->None:
        super().__init__()
        self.dropout=nn.Dropout(dropout)
        self.norm=LayerNormalization()

    def forward(self,x,sublayer):
        return x+self.dropout(sublayer(self.norm(x)))

#This class Consists of 2 Residual Connection of MHA and FFrwd following the encoder Block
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

    def forward(self,x,mask):
        for layer in self.layers:
            x=layer(x)
        return self.norm(x)
        