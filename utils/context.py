import torch
from typing import Tuple

class Context:
    """
    Data class to store context information for VRP problems.
    
    Attributes:
        route_plan_0x: Route plan representation
        visited_time: Time when each node was visited
        cum_demand: Cumulative demand up to each node
        partial_sum_wrt_route_plan: Partial sums with respect to route plan
        service_end: Service end time for each node
        partial_sum_time_route_plan: Partial sum of time with respect to route plan
        cum_cost: Cumulative cost
        partial_sum_cost_route_plan: Partial sum of cost with respect to route plan
    """
    
    def __init__(self, 
                 route_plan_0x: torch.Tensor,
                 visited_time: torch.Tensor,
                 cum_demand: torch.Tensor,
                 partial_sum_wrt_route_plan: torch.Tensor,
                 service_end: torch.Tensor,
                 partial_sum_time_route_plan: torch.Tensor,
                 cum_cost: torch.Tensor,
                 partial_sum_cost_route_plan: torch.Tensor):
        """
        Initialize a Context instance with all required attributes.
        """
        self.route_plan_0x = route_plan_0x
        self.visited_time = visited_time
        self.cum_demand = cum_demand
        self.partial_sum_wrt_route_plan = partial_sum_wrt_route_plan
        self.service_end = service_end
        self.partial_sum_time_route_plan = partial_sum_time_route_plan
        self.cum_cost = cum_cost
        self.partial_sum_cost_route_plan = partial_sum_cost_route_plan
    
    @classmethod
    def from_tuple(cls, context_tuple: Tuple[torch.Tensor, ...]):
        """
        Create a Context instance from a tuple, maintaining backward compatibility.
        
        Args:
            context_tuple: Tuple containing the 8 context attributes in order
            
        Returns:
            Context: A new Context instance
        """
        assert len(context_tuple) == 8, f"Expected 8 elements in context tuple, got {len(context_tuple)}"
        return cls(*context_tuple)
    
    def to_tuple(self) -> Tuple[torch.Tensor, ...]:
        """
        Convert Context instance to tuple, maintaining backward compatibility.
        
        Returns:
            Tuple: Tuple containing all context attributes in order
        """
        return (
            self.route_plan_0x,
            self.visited_time,
            self.cum_demand,
            self.partial_sum_wrt_route_plan,
            self.service_end,
            self.partial_sum_time_route_plan,
            self.cum_cost,
            self.partial_sum_cost_route_plan
        )
    
    def clone(self) -> 'Context':
        """
        Create a deep copy of the Context instance.
        
        Returns:
            Context: A new Context instance with cloned attributes
        """
        return Context(
            self.route_plan_0x.clone(),
            self.visited_time.clone(),
            self.cum_demand.clone(),
            self.partial_sum_wrt_route_plan.clone(),
            self.service_end.clone(),
            self.partial_sum_time_route_plan.clone(),
            self.cum_cost.clone(),
            self.partial_sum_cost_route_plan.clone()
        )
    
    def __getitem__(self, index: int) -> torch.Tensor:
        """
        Allow index-based access for backward compatibility.
        
        Args:
            index: Index of the attribute to access
            
        Returns:
            torch.Tensor: The requested attribute
        """
        return self.to_tuple()[index]
    
    def __len__(self) -> int:
        """
        Return the number of attributes, for backward compatibility.
        
        Returns:
            int: Always returns 8
        """
        return 8
    
    def to(self, device: torch.device) -> 'Context':
        """
        Move all attributes to the specified device.
        
        Args:
            device: Target device
            
        Returns:
            Context: A new Context instance with attributes on the specified device
        """
        return Context(
            self.route_plan_0x.to(device),
            self.visited_time.to(device),
            self.cum_demand.to(device),
            self.partial_sum_wrt_route_plan.to(device),
            self.service_end.to(device),
            self.partial_sum_time_route_plan.to(device),
            self.cum_cost.to(device),
            self.partial_sum_cost_route_plan.to(device)
        )
    
    def detach(self) -> 'Context':
        """
        Detach all attributes from the computation graph.
        
        Returns:
            Context: A new Context instance with detached attributes
        """
        return Context(
            self.route_plan_0x.detach(),
            self.visited_time.detach(),
            self.cum_demand.detach(),
            self.partial_sum_wrt_route_plan.detach(),
            self.service_end.detach(),
            self.partial_sum_time_route_plan.detach(),
            self.cum_cost.detach(),
            self.partial_sum_cost_route_plan.detach()
        )
