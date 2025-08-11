"""
Library functions for use in external notebooks and python files.
"""

import csv
import dataclasses
import enum
import os
from pathlib import Path
from typing import Callable

import diffrax
import jax
import jax.numpy as jnp

# Populated for quick lookup without recursion after first execution
REPO_ROOT_PATH = None


def get_repo_root_path() -> Path:
    """
    Recurse up to depth 10 from current working directory to find`requirements.txt` or
    `pyproject.toml`.
    """
    if REPO_ROOT_PATH is not None:
        return REPO_ROOT_PATH

    def check_dir(curr_dir: Path, depth: int):
        if "pyproject.toml" in os.listdir(curr_dir) or "requirements.txt" in os.listdir(
            curr_dir
        ):
            return curr_dir
        if depth < 10:
            return check_dir(curr_dir.parent, depth + 1)
        raise FileNotFoundError(
            "Could not find `requirements.txt` or `pyproject.toml`!"
        )

    return check_dir(Path(os.path.abspath(".")), 0)


class SecondOrderSystemParameterType(enum.Enum):
    """
    Enumerates the parameters of a second order system model.
    Used for indexing into JAX arrays via `enum.value` calls.
    """

    NATURAL_FREQUENCY = 0
    DAMPING_RATIO = 1


@dataclasses.dataclass(frozen=True)
class SecondOrderSystemParameters:
    """
    Dataclass that holds parameters of a second order system.
    Can pack into a JAX array obeying the `SecondOrderSystemParameterType` enum on demand.
    """

    natural_frequency: float
    damping_ratio: float

    def to_jax_array(self) -> jax.Array:
        """
        Pack parameters into a JAX array following the `SecondOrderSystemParameterType` enumeration.
        """
        out = jnp.zeros((len(SecondOrderSystemParameterType)))
        out = out.at[SecondOrderSystemParameterType.DAMPING_RATIO.value].set(
            self.damping_ratio
        )
        out = out.at[SecondOrderSystemParameterType.NATURAL_FREQUENCY.value].set(
            self.natural_frequency
        )
        return out


class SecondOrderSystemStateType(enum.Enum):
    """
    Convenience enumeration of second order system model's state variables.
    Used to pack and unpack variables into JAX arrays.
    """

    POSITION = 0
    VELOCITY = 1


@dataclasses.dataclass(frozen=True)
class SecondOrderSystemState:
    """
    Dataclass that holds a second order system model's states variable info.  Can be packed into a
    JAX array on demand following the convention in `SecondOrderSystemStateType`.
    """

    position: float
    velocity: float

    def to_jax_array(self) -> jax.Array:
        """
        Pack into a JAX array based on the `SecondOrderSystemStateType` enum.
        """
        out = jnp.zeros((len(SecondOrderSystemStateType)))
        out = out.at[SecondOrderSystemStateType.POSITION.value].set(self.position)
        out = out.at[SecondOrderSystemStateType.VELOCITY.value].set(self.velocity)
        return out


def second_order_system_vf(t: float, state: jax.Array, params: jax.Array) -> jax.Array:
    """
    Vector field for an second order system.

    Args:
        state: jnp.Array.  Packed form of a `SecondOrderSystemState`.
        Params: jnp.Array.  Packed form of a `SecondOrderSystemParameters`.
        t: float.  Time to evaluate the vector field at.
    Returns:
        vf: jnp.Array of the vector field for a second order system evaluated with provided
        parameters, state, and time.
    """
    # out = jnp.zeros_like(state)
    # # Derivative of position
    # out = out.at[SecondOrderSystemStateType.POSITION.value].set(
    #     state[SecondOrderSystemStateType.VELOCITY.value],
    # )
    # # Derivative of velocity
    # out = out.at[SecondOrderSystemStateType.VELOCITY.value].set(
    #     -2
    #     * params[SecondOrderSystemParameterType.DAMPING_RATIO.value]
    #     * params[SecondOrderSystemParameterType.NATURAL_FREQUENCY.value]
    #     * state[SecondOrderSystemStateType.VELOCITY.value]
    #     - state[SecondOrderSystemStateType.POSITION.value]
    #     * params[SecondOrderSystemParameterType.NATURAL_FREQUENCY.value] ** 2.0
    # )
    inter_hmap = {
        SecondOrderSystemStateType.POSITION: state[
            SecondOrderSystemStateType.VELOCITY.value
        ],
        SecondOrderSystemStateType.VELOCITY: -2
        * params[SecondOrderSystemParameterType.DAMPING_RATIO.value]
        * params[SecondOrderSystemParameterType.NATURAL_FREQUENCY.value]
        * state[SecondOrderSystemStateType.VELOCITY.value]
        - state[SecondOrderSystemStateType.POSITION.value]
        * params[SecondOrderSystemParameterType.NATURAL_FREQUENCY.value] ** 2.0,
    }
    return jnp.array(
        [inter_hmap[state_enum] for state_enum in SecondOrderSystemStateType]
    )


@dataclasses.dataclass(frozen=True)
class SolverParameters:
    """
    Parameters required to construct a basic `diffrax` solver for an ODE.
    """

    t0: float
    t1: float
    dt: float


def generate_trace(
    vector_field: Callable[[float, jax.Array, jax.Array], jax.Array],
    ode_params: SecondOrderSystemParameters,
    ode_initial_state: SecondOrderSystemState,
    solver_params: SolverParameters,
) -> jax.Array:
    """
    Build a `diffrax` solver for an ODE with the given parameters, using the provided vector field
    function, initial state, and ODE parameters and integrate, returning the `diffrax.Solution`.

    Args:
        vector_field: Function defining the vector field, maps from time, state, and parameter args
        to the differential equation right-hand-side (vector field).
        ode_params: `SecondOrderSystemParameters` describing the parameters of the ODE to integrate.
        ode_initial_state: `SecondOrderSystemState` describing the initial state to integrate from.
        solver_params: `SolverParameters` for building a basid `diffrax` ODE solver.

    Returns:
        `diffrax.Solution` corresponding to the solution of the ODE.
    """
    term = diffrax.ODETerm(vector_field)
    solution_times = jnp.linspace(
        solver_params.t0,
        solver_params.t1,
        int(jnp.ceil(abs(solver_params.t1 - solver_params.t0) / solver_params.dt) + 1),
    )
    saveat = diffrax.SaveAt(ts=solution_times)
    solver = diffrax.Dopri5()
    sol = diffrax.diffeqsolve(
        term,
        solver,
        t0=solver_params.t0,
        t1=solver_params.t1,
        dt0=solver_params.dt,
        y0=ode_initial_state.to_jax_array(),
        saveat=saveat,
        args=ode_params.to_jax_array(),
    )
    return sol


def write_trace_to_csv(trace: diffrax.Solution, csv_name: str) -> None:
    """
    Dump a `diffrax.Solution` into a CSV with the given name, in the  "in" data subdir.
    TODO: abstract this over generic ODE type, since in principle it doesn't matter
    """
    if not csv_name.endswith(".csv"):
        if "." not in csv_name:
            csv_name += ".csv"
        else:
            raise KeyError("Name of file has incorrect extension!")

    with open(
        get_repo_root_path() / "data" / "in" / csv_name,
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.writer(f, delimiter=",")
        # First write headers
        writer.writerow(
            ["TIME"] + [state_enum.name for state_enum in SecondOrderSystemStateType]
        )

        for i, t in enumerate(trace.ts):
            writer.writerow(
                [t]
                + [
                    trace.ys[i, state_enum.value]
                    for state_enum in SecondOrderSystemStateType
                ]
            )


# Now that we've filled CSVs with dummy data....time to reverse it.
# Load all the data back in from the CSV files and pack it into a data collection.
# Prep it for estimation use.


@dataclasses.dataclass
class DataSet:
    """
    Data from a single trajectory, loaded from simulation/testing.
    """

    time: jax.Array
    data_out: jax.Array
    output_stddev: jax.Array
    initial_state: jax.Array


@dataclasses.dataclass
class DataCollection:
    """
    Data loaded from multiple trajectories/runs.
    """

    datasets: list[DataSet] = dataclasses.field(default_factory=list)

    def add_to_collection(self, dataset: DataSet) -> None:
        """
        Add a new dataset to the collection.
        """
        self.datasets.append(dataset)


def log_probability_dataset(
    ode_parameters: jax.Array, dataset: DataSet, solver_parameters: SolverParameters
) -> jax.Array:
    pass
