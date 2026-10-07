# python -m Hetero_learnware_main.core.specification.distance

import torch
from learnware.utils import allocate_cuda_idx, choose_device


class MMDDistance:

    def __init__(
        self,
        task_type: str,
        gamma: float,
        cond_mmd_coef: float = 1,
        num_bins: int = None,
        cuda_idx: int = None,
    ):
        self.task_type = task_type
        self.cond_mmd_coef = cond_mmd_coef
        self.num_bins = num_bins
        self.gamma = gamma

        if task_type not in ["classification", "regression"]:
            raise ValueError(
                f"Task type {task_type} not supported. Use 'classification' or 'regression'"
            )
        if task_type == "regression" and num_bins is None:
            raise ValueError("num_bins must be provided for regression tasks")

        self.cuda_idx = allocate_cuda_idx() if cuda_idx is None else cuda_idx
        self.device = choose_device(cuda_idx=self.cuda_idx)
        
        self._cached_quantiles = None
        self._cached_labels = None

    def _check_same_device(self, *args):
        """
        Check if all the input tensors are on the same device.

        Parameters
        ----------
        args : list
            List of tensors to check.

        Returns
        -------
        bool
            True if all tensors are on the same device, False otherwise.
        """
        devices = [arg.device for arg in args]
        if all(device == devices[0] for device in devices) is False:
            raise ValueError("All input tensors must be on the same device.")

    def _to_same_device(self, *args):
        """
        Move all the input tensors to the same device.

        Parameters
        ----------
        args : list
            List of tensors to move to the same device.

        Returns
        -------
        list
            List of tensors on the same device.
        """
        device = self.device
        return [arg.to(device) for arg in args]

    def _compute_bin_mask(self, y: torch.Tensor, quantiles: torch.Tensor):
        """
        Build regression-bin masks for conditional MMD.
        
        Parameters
        ----------
        y : torch.Tensor
            Target values.
        quantiles : torch.Tensor
            Quantile boundaries used to define bins.

        Returns
        -------
        torch.Tensor
            Boolean bin-membership mask with shape (n_samples, n_bins).
        """
        n_bins = len(quantiles) - 1
        mask = torch.zeros(len(y), n_bins, dtype=torch.bool, device=y.device)
        
        for i in range(n_bins):
            mask[:, i] = (y >= quantiles[i]) & (y < quantiles[i + 1])
        
        return mask

    def _gaussian_kernel(self, x1: torch.Tensor, x2: torch.Tensor):
        """
        Compute the Gaussian kernel between two sets of samples.

        Parameters
        ----------
        x1 : torch.Tensor
            First set of samples.
        x2 : torch.Tensor
            Second set of samples.

        Returns
        -------
        torch.Tensor
            The computed Gaussian kernel matrix.
        """
        x1_norm = torch.sum(x1 * x1, dim=1, keepdim=True)
        x2_norm = torch.sum(x2 * x2, dim=1, keepdim=True)
        
        X12norm = x1_norm - 2 * torch.mm(x1, x2.T) + x2_norm.T
        return torch.exp(-X12norm * self.gamma)

    def _compute_mmd(
        self,
        user_X: torch.Tensor,
        user_weight: torch.Tensor,
        target_X: torch.Tensor,
        target_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the Maximum Mean Discrepancy (MMD) between the user and target datasets.

        Parameters
        ----------
        user_X : torch.Tensor
            Transformed user data.
        user_weight : torch.Tensor
            Weights of the user data.
        target_X : torch.Tensor
            Target data.
        target_weight : torch.Tensor
            Weights of the target data.

        Returns
        -------
        torch.Tensor
            The computed MMD loss.
        """
        self._check_same_device(user_X, user_weight, target_X, target_weight)

        user_weight_T = user_weight.T
        target_weight_T = target_weight.T
        
        term1 = torch.sum(
            self._gaussian_kernel(user_X, user_X) * torch.mm(user_weight_T, user_weight)
        )
        term2 = torch.sum(
            self._gaussian_kernel(user_X, target_X) * torch.mm(user_weight_T, target_weight)
        )
        term3 = torch.sum(
            self._gaussian_kernel(target_X, target_X) * torch.mm(target_weight_T, target_weight)
        )
        return term1 - 2 * term2 + term3

    def _compute_conditioned_mmd(
        self,
        user_X: torch.Tensor,
        user_weight: torch.Tensor,
        user_y: torch.Tensor,
        target_X: torch.Tensor,
        target_weight: torch.Tensor,
        target_y: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the conditioned MMD for classification or regression tasks.
        For classification, groups are formed based on class labels.
        For regression, data is binned into quantiles.

        Parameters
        ----------
        user_X : torch.Tensor
            Transformed user data.
        user_weight : torch.Tensor
            Weights of the user data.
        user_y : torch.Tensor
            Labels or continuous values of the user data.
        target_X : torch.Tensor
            Target data.
        target_weight : torch.Tensor
            Weights of the target data.
        target_y : torch.Tensor
            Labels or continuous values of the target data.
        task_type : str, optional
            Task type, either 'classification' or 'regression'.

        Returns
        -------
        torch.Tensor
            The computed conditioned MMD loss.
        """
        self._check_same_device(
            user_X, user_weight, user_y, target_X, target_weight, target_y
        )

        if self.task_type == "classification":
            if self._cached_labels is None:
                self._cached_labels = torch.unique(torch.cat([user_y, target_y]))
            labels = self._cached_labels
        elif self.task_type == "regression" and self.num_bins is not None:
            if self._cached_quantiles is None:
                # Combine all values and compute quantile edges
                all_values = torch.cat([user_y, target_y])
                self._cached_quantiles = torch.quantile(
                    all_values,
                    torch.linspace(0, 1, self.num_bins + 1)
                    .to(all_values.dtype)
                    .to(self.device),
                )
            quantiles = self._cached_quantiles
            labels = (quantiles[:-1] + quantiles[1:]) / 2  # Compute midpoints for bin labels
        else:
            raise ValueError(
                "Invalid task type or num_bins not provided for regression."
            )

        total_mmd = 0.0

        for i, label in enumerate(labels):
            if self.task_type == "classification":
                user_indices = user_y == label
                target_indices = target_y == label
            else:  # regression
                user_indices = (user_y >= quantiles[i]) & (user_y < quantiles[i + 1])
                target_indices = (target_y >= quantiles[i]) & (target_y < quantiles[i + 1])

            if user_indices.any() and target_indices.any():
                user_X_label = user_X[user_indices]
                user_weight_label = user_weight[:, user_indices]
                target_X_label = target_X[target_indices]
                target_weight_label = target_weight[:, target_indices]

                mmd_label = self._compute_mmd(
                    user_X_label, user_weight_label, target_X_label, target_weight_label
                )
                total_mmd += mmd_label

        return total_mmd

    def _compute_total_mmd(
        self,
        user_X: torch.Tensor,
        user_weight: torch.Tensor,
        user_y: torch.Tensor,
        target_X: torch.Tensor,
        target_weight: torch.Tensor,
        target_y: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the total MMD for classification or regression tasks.
        For classification, groups are formed based on class labels.
        For regression, data is binned into quantiles.

        Parameters
        ----------
        user_X : torch.Tensor
            Transformed user data.
        user_weight : torch.Tensor
            Weights of the user data.
        user_y : torch.Tensor
            Labels or continuous values of the user data.
        target_X : torch.Tensor
            Target data.
        target_weight : torch.Tensor
            Weights of the target data.
        target_y : torch.Tensor
            Labels or continuous values of the target data.
        task_type : str, optional
            Task type, either 'classification' or 'regression'.

        Returns
        -------
        torch.Tensor
            The computed total MMD loss.
        """
        mmd = self._compute_mmd(user_X, user_weight, target_X, target_weight)
        cond_mmd = self._compute_conditioned_mmd(
            user_X,
            user_weight,
            user_y,
            target_X,
            target_weight,
            target_y,
        )
        total_mmd = mmd + self.cond_mmd_coef * cond_mmd
        return total_mmd, mmd, cond_mmd

    def generate_class_mmd_matrix(
        self,
        user_X: torch.Tensor,
        user_weight: torch.Tensor,
        user_y: torch.Tensor,
        target_X: torch.Tensor,
        target_weight: torch.Tensor,
        target_y: torch.Tensor,
    ):
        """
        Generate a matrix where the element at (i, j) is the MMD distance between
        class i in the source data and class j in the target data.

        Parameters
        ----------
        user_X : torch.Tensor
            Transformed user data.
        user_weight : torch.Tensor
            Weights of the user data.
        user_y : torch.Tensor
            Labels or continuous values of the user data.
        target_X : torch.Tensor
            Target data.
        target_weight : torch.Tensor
            Weights of the target data.
        target_y : torch.Tensor
            Labels or continuous values of the target data.

        Returns
        -------
        torch.Tensor
            The computed MMD matrix.
        """
        self._check_same_device(
            user_X, user_weight, user_y, target_X, target_weight, target_y
        )

        if self.task_type == "classification":
            user_labels = torch.unique(user_y)
            target_labels = torch.unique(target_y)
        elif self.task_type == "regression" and self.num_bins is not None:
            if self._cached_quantiles is None:
                # Combine all values and compute quantile edges
                all_values = torch.cat([user_y, target_y])
                self._cached_quantiles = torch.quantile(
                    all_values,
                    torch.linspace(0, 1, self.num_bins + 1)
                    .to(all_values.dtype)
                    .to(self.device),
                )
            quantiles = self._cached_quantiles
            user_labels = (quantiles[:-1] + quantiles[1:]) / 2  # Compute midpoints for bin labels
            target_labels = user_labels
        else:
            raise ValueError(
                "Invalid task type or num_bins not provided for regression."
            )

        num_user_labels = len(user_labels)
        num_target_labels = len(target_labels)

        mmd_matrix = torch.zeros(
            (num_user_labels, num_target_labels), device=self.device
        )

        for i, user_label in enumerate(user_labels):
            for j, target_label in enumerate(target_labels):
                if self.task_type == "classification":
                    user_indices = user_y == user_label
                    target_indices = target_y == target_label
                elif self.task_type == "regression":
                    user_indices = (user_y >= quantiles[i]) & (user_y < quantiles[i + 1])
                    target_indices = (target_y >= quantiles[j]) & (target_y < quantiles[j + 1])

                if user_indices.any() and target_indices.any():
                    user_X_label = user_X[user_indices]
                    user_weight_label = user_weight[:, user_indices]
                    target_X_label = target_X[target_indices]
                    target_weight_label = target_weight[:, target_indices]

                    mmd_value = self._compute_mmd(
                        user_X_label,
                        user_weight_label,
                        target_X_label,
                        target_weight_label,
                    )
                    mmd_matrix[i, j] = mmd_value

        # transform the mmd_matrix to a numpy array
        mmd_matrix = mmd_matrix.cpu().detach().numpy()
        mmd_matrix = mmd_matrix.tolist()

        return mmd_matrix


def calculate_laplacian_regularizer(X, model_output):
    W = construct_weight_matrix(X)
    D = torch.diag(W.sum(dim=1))
    L = D - W
    f = model_output
    laplacian_regularizer = torch.trace(f.T @ L @ f)
    return laplacian_regularizer


def construct_weight_matrix(X, sigma=1.0):
    pairwise_dists = torch.cdist(X, X, p=2)
    W = torch.exp(-(pairwise_dists**2) / (2 * sigma**2))
    return W
