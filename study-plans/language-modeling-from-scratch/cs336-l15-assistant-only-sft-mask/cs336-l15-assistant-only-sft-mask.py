import torch

def assistant_only_sft_mask(
    input_ids: torch.Tensor, role_ids: torch.Tensor,
    attention_mask: torch.Tensor, assistant_role: int = 1,
) -> dict:
    """
    Returns a dict: labels (input token dtype), loss_mask (Boolean tensor).
    """
    # clone for input to avoid disrupting the original
    clone= input_ids.clone()
    # Based on roles assign T and 
    # This problem requires us to check whether the current and previous tokens are real / attend to each other
    # loss_mask = (role_ids == assistant_role) & attention_mask.bool
    new_val = torch.full((clone.size(0), 1), -100, dtype=clone.dtype)

    attended = attention_mask.bool()                  # make sure it is True/False
    is_target = role_ids[:,1:]== assistant_role     # is the NEXT token the assistant's?
    both_real = attended[:, :-1] & attended[:, 1:]    # are current AND next both real?
    # Before we apply auto-regression check whether token is real
    # for token , bool in zip(cloned,attention_mask):
    #     if bool== true: # Check if token is real
    #             for i in loss_mask:
    #                 if bool!=i:
    #                     cloned[i] = -100 # Mask
    #                 else:
    #                     continue
    # Mask non-assistant or padding tokens with -100
    # for b in range(cloned.size(0)):
    #     for t in range(cloned.size(1)):
    #         if not attention_mask[b, t] or not loss_mask[b, t]:
    #             cloned[b, t] = -100  # Mask
    # cloned = clone.masked_fill(~loss_mask,-100)
    keep = torch.zeros_like(attended)
    keep[:,:-1]= is_target & both_real
    # Next step is to chop the token at 0 then add -100 which rep the last token regressive's value because we did not execute it in the loop
    # new_val = torch.tensor([-100])
    # labels = torch.cat([cloned,new_val],dim=-1)
    # label = labels[:, 1:]
    # loss = label > new_val
    next_ids = torch.cat([clone[:, 1:], new_val], dim=-1) 
    cloned = next_ids.masked_fill(~keep,-100)

    # label = labels[:, 1:]
    
    return {'labels': cloned,
    'loss_mask': keep }