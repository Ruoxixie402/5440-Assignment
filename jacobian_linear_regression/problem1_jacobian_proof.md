# Problem 1 — The Differential in Standard Coordinates Is the Jacobian (5 points)

Let \(f:\mathbb{R}^{n}\to\mathbb{R}^{m}\) be smooth and write \(f=(f_1,\ldots,f_m)\). Fix \(x\in\mathbb{R}^{n}\). By differentiability there exists a unique linear map \(df_x:\mathbb{R}^{n}\to\mathbb{R}^{m}\) such that

$$
f(x+h)=f(x)+df_x(h)+r(h),\qquad
\lim_{\lVert h\rVert\to0}\frac{\lVert r(h)\rVert}{\lVert h\rVert}=0.
$$

Let \(e_j\) be the \(j\)-th standard basis vector of \(\mathbb{R}^{n}\). Choose \(h=te_j\), with \(t\ne0\). The differentiability expansion and linearity of \(df_x\) give

$$
\frac{f(x+te_j)-f(x)}{t}
=df_x(e_j)+\frac{r(te_j)}{t}.
$$

Since \(\lVert r(te_j)\rVert/|t|\to0\), taking \(t\to0\) yields

$$
df_x(e_j)
=\lim_{t\to0}\frac{f(x+te_j)-f(x)}{t}
=\frac{\partial f}{\partial x_j}(x)
=\begin{pmatrix}
\partial f_1/\partial x_j(x)\\
\vdots\\
\partial f_m/\partial x_j(x)
\end{pmatrix}.
$$

The \(j\)-th column of the matrix of a linear transformation relative to standard bases is its image of \(e_j\). Therefore, for the matrix \(A=[df_x]_{\mathrm{standard}}\),

$$
A_{ij}=(df_x(e_j))_i=\frac{\partial f_i}{\partial x_j}(x).
$$

Thus,

$$
\boxed{[df_x]_{\mathrm{standard}}=J_f(x)
=\begin{pmatrix}
\frac{\partial f_1}{\partial x_1}&\cdots&\frac{\partial f_1}{\partial x_n}\\
\vdots&\ddots&\vdots\\
\frac{\partial f_m}{\partial x_1}&\cdots&\frac{\partial f_m}{\partial x_n}
\end{pmatrix}_{x}}.
$$

Equivalently, for any \(v=\sum_{j=1}^{n}v_je_j\), linearity implies \(df_x(v)=J_f(x)v\). This proves both the matrix-element identity and the Jacobian representation. **Q.E.D.**
