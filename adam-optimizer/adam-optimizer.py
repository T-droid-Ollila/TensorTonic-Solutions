import numpy as np

def adam_step(
    param: list,
    grad: list,
    m: list,
    v: list,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    """
    Returns (param_new, m_new, v_new) as NumPy array
    """
    param = np.asarray(param, dtype=float)
    grad = np.asarray(grad, dtype=float)
    m = np.asarray(m, dtype=float)
    v = np.asarray(v, dtype=float)
    
    # 1. Update biased first moment estimate (momentum)
    m_new = beta1 * m + (1 - beta1) * grad

    # 2. Update biased second raw moment estimate (uncentered variance)
    v_new = beta2 * v + (1 - beta2) * np.power(grad, 2)

    # 3. Compute bias-corrected first and second moment estimates
    m_hat = m_new / (1 - beta1 ** t)
    v_hat = v_new / (1 - beta2 ** t)

    # 4. Update parameters element-wise
    param -= lr * (m_hat / (np.sqrt(v_hat) + eps))

    # Return updated params and the RAW moments (m_new, v_new) for the next step
    return param, m_new, v_new