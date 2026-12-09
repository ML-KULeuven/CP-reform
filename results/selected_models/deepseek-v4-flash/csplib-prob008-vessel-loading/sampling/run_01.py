import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Builds a CPMpy model for the vessel loading problem.
    
    The model uses a Boolean for orientation, linear shape constraints,
    and explicit Boolean variables for each pairwise relative position.
    """
    # Unpack data
    deck_width   = data["deck_width"]
    deck_length  = data["deck_length"]
    n            = data["n_containers"]
    width        = data["width"]
    length       = data["length"]
    classes      = data["classes"]
    separation   = data["separation"]
    
    model = cp.Model()
    
    # Decision variables
    left   = [None] * n
    right  = [None] * n
    bottom = [None] * n
    top    = [None] * n
    rot    = [None] * n  # orientation: 0 normal, 1 rotated
    
    for i in range(n):
        w = width[i]
        l = length[i]
        min_dim = min(w, l)
        
        # Tighter domains based on the smallest dimension
        left[i]   = cp.intvar(0, deck_width  - min_dim, name=f"left_{i}")
        right[i]  = cp.intvar(min_dim, deck_width,       name=f"right_{i}")
        bottom[i] = cp.intvar(0, deck_length - min_dim,  name=f"bottom_{i}")
        top[i]    = cp.intvar(min_dim, deck_length,      name=f"top_{i}")
        rot[i]    = cp.boolvar(name=f"rot_{i}")
        
        # Linear shape constraint (avoids disjunction)
        model += (right[i] - left[i] == w - rot[i] * (w - l))
        model += (top[i] - bottom[i] == l - rot[i] * (l - w))
    
    # Pairwise no‑overlap with separation
    # For each unordered pair (i,j) we create four Boolean variables
    # and enforce that at least one is true.
    for i in range(n):
        for j in range(i + 1, n):
            sep = separation[classes[i]-1][classes[j]-1]
            ci = classes[i]-1
            cj = classes[j]-1
            sep = separation[ci][cj]   # class index adjustment already done inside loop
            
            b_left  = cp.boolvar(name=f"left_{i}_{j}")
            b_right = cp.boolvar(name=f"right_{i}_{j}")
            b_below = cp.boolvar(name=f"below_{i}_{j}")
            b_above = cp.boolvar(name=f"above_{i}_{j}")
            
            model += b_left.implies(right[i] + sep <= left[j])
            model += b_right.implies(left[i] >= right[j] + sep)
            model += b_below.implies(top[i] + sep <= bottom[j])
            model += b_above.implies(bottom[i] >= top[j] + sep)
            
            # At least one relative position must hold
            model += (b_left | b_right | b_below | b_above)
    
    # Extractor
    def extractor():
        return {
            "left":   [v.value() for v in left],
            "right":  [v.value() for v in right],
            "top":    [v.value() for v in top],
            "bottom": [v.value() for v in bottom],
        }
    
    return model, extractor