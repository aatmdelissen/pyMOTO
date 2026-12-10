import sys
import warnings
import inspect
import time
import copy
from typing import Union, List, Any, Iterable, Set, Tuple, Dict
from abc import ABC, abstractmethod
from collections.abc import Callable
from .utils import _parse_to_list


# Local helper functions
def err_fmt(*args, prefix: str = '\t| ') -> str:
    """Format error strings for locating Modules and Signals"""
    return "\n".join((f"{prefix}{a}" for a in args))


def colored(r, g, b, text):
    """Colored console text"""
    return "\033[38;2;{};{};{}m{} \033[0;0m".format(r, g, b, text)


def stderr_warning(text):
    """Issue a (colored) warning"""
    filename, line, func = get_init_loc()
    warnings.warn_explicit(colored(128, 128, 0, "\nWarning: " + text), RuntimeWarning, filename, line)


def get_init_loc():
    """Get the location (outside of this file) where the 'current' function is called"""
    stk = inspect.stack()
    frame = None
    for fr in stk:
        if fr[1] != __file__:
            frame = fr
            break
    if frame is None:
        return "N/A", "N/A", "N/A"
    _, filename, line, func, _, _ = frame
    return filename, line, func


def get_init_str():
    filename, line, func = get_init_loc()
    return f'File "{filename}", line {line}, in {func}'


def fmt_slice(sl):
    """Formats slices as string
    :param sl: Generic slice or tuple of slices
    :return: Slice(s) formatted as string
    """
    if isinstance(sl, tuple):
        return ", ".join([fmt_slice(sli) for sli in sl])
    elif isinstance(sl, slice):
        return (
            f"{'' if sl.start is None else sl.start}:"
            f"{'' if sl.stop is None else sl.stop}:"
            f"{'' if sl.step is None else sl.step}"
        )
    elif hasattr(sl, "size") and sl.size > 4:
        ndim = sl.ndim if hasattr(sl, "ndim") else 1
        return "[" * ndim + "..." + "]" * ndim
    else:
        return str(sl)


class Signal:
    """
    Manages the state data, sensitivities, and connects module in- and outputs

    Initialize using Signal()
    Optional arguments: tag (string)
    Optional keyword arguments: tag=(string)

    >> Signal('x1')

    >> Signal(tag='x2')

    """

    def __init__(self, tag: str = "", state: Any = None, sensitivity: Any = None, min: Any = None, max: Any = None):
        """
        Keyword Args:
            tag: The name of the signal
            state: The initialized state
            sensitivity: The initialized sensitivity
            min: Minimum allowed value
            max: Maximum allowed value
        """
        self.tag = tag
        self.state = state
        self.sensitivity = sensitivity
        self.min = min
        self.max = max
        self.keep_alloc = sensitivity is not None

        # Save error string to location where it is initialized
        self._init_loc = get_init_str()

    def _err_addnote(self, e: BaseException, err_msg: str = None):
        signal_error_identifier = f"Above error was raised in Signal '{self.tag}', initialized in {self._init_loc}"
        if getattr(e, '__notes__', None) is None or not any([signal_error_identifier in m for m in e.__notes__]):
            e.add_note(err_fmt(signal_error_identifier))
        if err_msg is not None:
            e.add_note(err_fmt(err_msg))

    def add_sensitivity(self, ds: Any):
        """Add a new term to internal sensitivity"""
        try:
            if ds is None:
                return
            if self.sensitivity is None:
                self.sensitivity = copy.deepcopy(ds)
            elif hasattr(self.sensitivity, "add_sensitivity"):
                # Allow user to implement a custom add_sensitivity function instead of __iadd__
                self.sensitivity.add_sensitivity(ds)
            else:
                self.sensitivity += ds
            return self
        except TypeError as e:
            senstype = type(self.sensitivity).__name__
            if isinstance(ds, type(self.sensitivity)):
                self._err_addnote(e, f"Cannot add to the sensitivity with type '{senstype}'")
            else:
                dstype = type(ds).__name__
                self._err_addnote(e, f"Adding wrong type '{dstype}' to the sensitivity of type '{senstype}'")
            raise
        except ValueError as e:
            sens_shape = self.sensitivity.shape if hasattr(self.sensitivity, "shape") else ()
            ds_shape = ds.shape if hasattr(ds, "shape") else ()
            self._err_addnote(e, f"Cannot add argument of shape {ds_shape} to the sensitivity of shape {sens_shape}")
            raise
        except Exception as e:
            self._err_addnote(e)
            raise

    def reset(self, keep_alloc: bool = None):
        """Reset the sensitivities to zero or None
        This must be called to clear internal memory of subsequent sensitivity calculations.

        Args:
            keep_alloc (bool): Keep the sensitivity allocation intact

        Returns:
            self
        """
        if self.sensitivity is None:
            return self
        if keep_alloc is None:
            keep_alloc = self.keep_alloc
        if keep_alloc:
            try:
                try:
                    self.sensitivity[...] = 0
                except TypeError:
                    self.sensitivity *= 0
            except TypeError:
                stderr_warning(
                    f"""reset() - Cannot keep allocation because the operands *= or [] are not defined for 
                    sensitivity type '{type(self.sensitivity).__name__}'
                    \n\tin Signal '{self.tag}', initialized in {self._init_loc}"""
                )
                self.sensitivity = None
        else:
            self.sensitivity = None
        return self

    def __getitem__(self, item):
        """Obtain a sliced signal, for using its partial contents.

        Args:
            item: Slice indices

        Returns:
            Sliced signal (SignalSlice)
        """
        return SignalSlice(self, item)

    def __str__(self):
        state_msg = f"state {self.state}" if self.state is not None else "empty state"
        state_msg = state_msg.split("\n")
        if len(state_msg) > 1:
            state_msg = state_msg[0] + " ... " + state_msg[-1]
        else:
            state_msg = state_msg[0]
        return f'Signal "{self.tag}" with {state_msg}'

    def __repr__(self):
        state_msg = f"state {self.state}" if self.state is not None else "empty state"
        state_msg = state_msg.split("\n")
        if len(state_msg) > 1:
            state_msg = state_msg[0] + " ... " + state_msg[-1]
        else:
            state_msg = state_msg[0]
        sens_msg = "empty sensitivity" if self.sensitivity is None else "non-empty sensitivity"
        return f'Signal "{self.tag}" with {state_msg} and {sens_msg} at {hex(id(self))}'


class SignalSlice(Signal):
    """Slice operator for a Signal
    The sliced values are referenced to their original source Signal, such that they can be used and updated in modules.
    This means that updating the values in this SignalSlice changes the data in its source Signal.
    """

    def __init__(self, base, sl, tag=None):
        self.base = base
        self.slice = sl
        self.keep_alloc = False  # Allocation must be False because sensitivity cannot be assigned with [] operator

        # for s in slice:
        if tag is None:
            self.tag = f"{self.base.tag}[{fmt_slice(self.slice)}]"
        else:
            self.tag = tag

        # Save error string to location where it is initialized
        self._init_loc = get_init_str()

        # Attempt a slice to fail fast
        self.state

    @property
    def state(self):
        try:
            return None if self.base.state is None else self.base.state[self.slice]
        except Exception as e:
            # Possibilities: Unslicable object (TypeError) or Wrong dimensions or out of range (IndexError)
            self._err_addnote(e)
            raise

    @state.setter
    def state(self, new_state):
        try:
            if self.base.state is None:
                raise ValueError("Cannot assign state, because state of unsliced signal is not set")
            self.base.state[self.slice] = new_state
        except Exception as e:
            # Possibilities: Unslicable object (TypeError) or Wrong dimensions or out of range (IndexError)
            self._err_addnote(e)
            raise

    @property
    def sensitivity(self):
        try:
            return None if self.base.sensitivity is None else self.base.sensitivity[self.slice]
        except Exception as e:
            # Possibilities: Unslicable object (TypeError) or Wrong dimensions or out of range (IndexError)
            self._err_addnote(e)
            raise

    @sensitivity.setter
    def sensitivity(self, new_sens):
        try:
            if self.base.sensitivity is None:
                # Initialize sensitivity of base-signal
                if new_sens is None:
                    return  # Sensitivity doesn't need to be initialized when it is set to None
                if self.base.state is None:
                    raise ValueError("Cannot initialize sensitivity because state of unsliced signal is not set")
                
                try:
                    self.base.sensitivity = self.base.state * 0  # Make a new copy with 0 values
                except TypeError as e:
                    basetypename = type(self.base.state).__name__
                    self._err_addnote(e, f"Could not initialize sensitivity for type '{basetypename}'")
                    raise

            if new_sens is None:
                new_sens = 0  # reset() uses this

            self.base.sensitivity[self.slice] = new_sens
        except Exception as e:
            # Possibilities: Unslicable object (TypeError) or Wrong dimensions or out of range (IndexError)
            self._err_addnote(e)
            raise

    def add_sensitivity(self, ds: Any):
        """Add a new term to internal sensitivity"""
        try:
            if ds is None:
                return
            if self.base.sensitivity is None:
                self.base.sensitivity = self.base.state * 0  # Zero-initialize base
                # self.sensitivity = copy.deepcopy(ds)

            if hasattr(self.sensitivity, "add_sensitivity"):
                # Allow user to implement a custom add_sensitivity function instead of __iadd__
                self.sensitivity.add_sensitivity(ds)
            else:
                try:
                    self.sensitivity += ds
                except ValueError as e:
                    sens_shape = self.sensitivity.shape if hasattr(self.sensitivity, "shape") else ()
                    ds_shape = ds.shape if hasattr(ds, "shape") else ()
                    self._err_addnote(e, f"Cannot add argument of shape {ds_shape} to the sensitivity of shape {sens_shape}")
                    raise
            return self
        except TypeError as e:
            sens_typename = type(self.sensitivity).__name__
            if isinstance(ds, type(self.sensitivity)):
                self._err_addnote(e, f"Cannot add to the sensitivity with type '{sens_typename}'")
            else:
                ds_typename = type(ds).__name__
                self._err_addnote(e, f"Adding wrong type '{ds_typename}' to the sensitivity '{sens_typename}'")
            raise
        except Exception as e:
            self._err_addnote(e)
            raise

    def reset(self, keep_alloc: bool = None):
        """Reset the sensitivities to zero or None
        This must be called to clear internal memory of subsequent sensitivity calculations.
        :param keep_alloc: Keep the sensitivity allocation intact?
        :return: self
        """
        if self.sensitivity is not None:
            self.sensitivity = None
        return self


def make_signals(*args: str, **kwargs: Any) \
        -> Union[Signal, Tuple[Signal], Dict[str, Signal], Tuple[Tuple[Signal], Dict[str, Signal]]]:
    """Batch-initialize a number of Signals.

    Example usage::

        s_a, s_b = make_signals('a', 'b')  # Initialize via arguments (args)
        assert s_a.tag == 'a'
        assert s_a.state is None

        sig_out = make_signals(c=1, d=3, e=5)  # Initialize via keyword arguments (kwargs)
        assert sig_out['c'].tag == 'c'
        assert sig_out['c'].state == 1

        sig_list, sig_dict = make_signals('a', 'b', c=1, d=3, e=5)  # Initialize from both
        assert sig_list[0].tag == 'a'
        assert sig_dict['c'].tag == 'c'
        assert sig_dict['c'].state == 1

    Args:
      - *args: Tags for a number of Signals, state will be empty
      - **kwargs: Keyword will be used as tag for Signal, while value will be set as the state

    Returns:
      Signals (`args` only), dict of signals (`kwargs only`), or tuple and dict of signals (both)
    """
    ret_args = tuple(Signal(tag) for tag in args)
    ret_kwargs = {tag: Signal(tag, val) for (tag, val) in kwargs.items()}
    if len(args) > 0 and len(kwargs) > 0:
        return ret_args, ret_kwargs
    elif len(args) > 0:
        assert len(kwargs) == 0
        if len(ret_args) == 1:
            return ret_args[0]
        else:
            return ret_args
    else:
        assert len(args) == 0
        assert len(kwargs) > 0
        return ret_kwargs


def _is_valid_signal(sig: Any):
    """Checks if the argument is a valid Signal object
    :param sig: The object to check
    :return: True if it is a valid Signal
    """
    if isinstance(sig, Signal):
        return True
    if all([hasattr(sig, f) for f in ["state", "sensitivity", "add_sensitivity", "reset"]]):
        return True
    return False


def _is_valid_module(mod: Any):
    """Checks if the argument is a valid Module object
    :param mod: The object to check
    :return: True if it is a valid Module
    """
    if issubclass(type(mod), Module):
        return True
    if hasattr(mod, "response") and hasattr(mod, "sensitivity") and hasattr(mod, "reset"):
        return True
    return False


def _get_sig_tag(sig: Any) -> str:
    """Get the tag of a signal, or generate a tag for non-signal

    Args:
        sig (Any): Signal nor non-signal

    Returns:
        str: Signal tag
    """
    if hasattr(sig, 'tag'):
        return str(sig.tag)
    else:
        return str(type(sig).__name__)
    

# Type definition for bound method
class BoundMethod:
    __self__: "Module"


BoundMethodT = Union[Callable, BoundMethod]
SignalsT = Union[Signal, Iterable[Signal]]


def _check_function_signature(fn: BoundMethodT, n_args: int = None) -> Tuple[int, int]:
    """Checks the function signature against given signal list

    - Only positional-only or positional-or-keyword arguments are allowed
      (https://peps.python.org/pep-0362/#parameter-object)
    - If `signals` is provided, the number of them is compared with the allowed min/max number of arguments

    Args:
        fn: response_ or sensitivity_ function of a Module
        n_args (optional): The numbere of positional arguments provided, which are checked with the function signature

    Returns:
        (min_args, max_args): Minimum and maximum number of accepted arguments to the function;
          `None` denotes an unlimited number of maximum arguments (caused by `*args`)
    """
    min_args, max_args = 0, 0
    clsname = type(fn.__self__).__name__ if hasattr(fn, '__self__') else 'UnknownModule'
    callstr = f"{clsname}.{fn.__name__}{inspect.signature(fn)}"
    # Loop over all the parameters defined for the function
    for s, p in inspect.signature(fn).parameters.items():
        if p.kind == inspect.Parameter.POSITIONAL_ONLY or p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
            if p.default == inspect.Parameter.empty:
                # No default argument is provided, a value MUST be provided
                min_args += 1
            if max_args is not None:
                max_args += 1
        elif p.kind == inspect.Parameter.VAR_POSITIONAL:
            # If *args is passed, the maximum number of arguments is unknown. Does not affect minimum number
            max_args = None
        elif p.kind == inspect.Parameter.KEYWORD_ONLY:
            raise SyntaxError(f'{callstr} may not contain keyword-only arguments "{p}"')
        elif p.kind == inspect.Parameter.VAR_KEYWORD:
            raise SyntaxError(f'{callstr} may not contain dict of keyword-only arguments "{p}"')

    # Check with signal list
    if n_args is not None:
        if n_args < min_args:
            raise TypeError(f"Not enough arguments ({n_args}) for {callstr}; expected {min_args}")
        if max_args is not None and n_args > max_args:
            raise TypeError(f"Too many arguments ({n_args}) for {callstr}; expected {max_args}")
    return min_args, max_args


def contains_signal(*args):
    """Test if the arguments a signal is contained"""
    return any([_is_valid_signal(s) for s in args])


class Module(ABC):
    """
    Main class: Module
    Transforms input signal to output signal and output signal sensitivity to input signal sensitivity

    Initialize using Module()
    >> Module(input, output)

    Multiple inputs and outputs:
    >> Module([input1, input2], [output1, output2])

    No tag:
    >> Module([input1, input2], [output1, output2])

    No outputs:
    >> Module([inputs])

    Using keywords:
    >> Module(sig_in=[inputs], sig_out=[outputs])
    """

    sig_in: List = None
    sig_out: List = None
    _init_loc: str = None

    def __init_subclass__(cls, *args, **kwargs):
        fwd = cls.__call__
        is_abstract = hasattr(fwd, "__isabstractmethod__") and fwd.__isabstractmethod__
        if not is_abstract:
            _check_function_signature(fwd)
            cls._orig_call = fwd
            cls._response = cls._wrap_connect(fwd, create=False)
            cls.__call__ = cls._wrap_connect(fwd, create=True)

    @classmethod
    def _wrap_connect(cls, response: BoundMethodT, create=True):
        # TODO Keyword arguments are not yet supported!
        # Response function CANNOT be a static method
        def wrapped(self, *args):
            # print("Pre-process")

            # Parse inputs
            inp = [s.state if _is_valid_signal(s) else s for s in args]
            all_constant = len(args) > 0 and not contains_signal(*args)

            if create and not all_constant:
                # Make a copy
                # self = copy.copy(self)
                self._init_loc = get_init_str()

                # Attach signals
                self.sig_in = _parse_to_list(args)

            # Calculate the actual response
            out = response(self, *inp)

            # print("Post-process")
            if all_constant:
                return out
            else:
                state_out = _parse_to_list(out)

                if create:
                    # Initialize a number of output signals with default names, when not generated by module itself
                    if self.sig_out is None:  
                        self.sig_out = [Signal(f"{type(self).__name__}_output{i}") for i in range(len(state_out))]

                    # Check if signals match _sensitivity() signature
                    _check_function_signature(self._sensitivity, self.n_out)

                    # Add to network(s)
                    for n in Network.active:
                        if self in n.mods:
                            raise RuntimeError("Module already in network, cannot add twice.")
                        n.append(self)

                # Check if enough outputs are calculated
                if len(state_out) != self.n_out:
                    raise TypeError("Number of responses calculated ({len(state_out)}) is unequal to number of output "
                                    "signals ({self.n_out})")

                # Update the output signals
                for i, val in enumerate(state_out):
                    self.sig_out[i].state = val

                if self.n_out == 0:
                    return
                elif self.n_out == 1:
                    return self.sig_out[0]
                else:
                    return tuple(self.sig_out)

        return wrapped

    def connect(self, sig_in: SignalsT, sig_out: SignalsT = None):
        """Connect without automatic adding to a function network"""
        # Parse inputs
        self._init_loc = get_init_str()

        # Attach input signals
        self.sig_in = _parse_to_list(sig_in)
        inp = [s.state if _is_valid_signal(s) else s for s in self.sig_in]

        # Calculate the actual response once
        out = _parse_to_list(self._orig_call(*inp))

        if sig_out is not None:
            self.sig_out = _parse_to_list(sig_out)
            if self.n_out != len(out):
                raise TypeError(f"""Number of responses calculated ({len(out)}) is unequal to 
                                number of output signals ({self.n_out})""")
        else:
            # Initialize a number of output signals with default names
            self.sig_out = [Signal(f"{type(self).__name__}_output{i}") for i in range(len(out))]

        # Check if signals match _sensitivity() signature
        _check_function_signature(self._sensitivity, self.n_out)

        # Update the output signals
        for i, val in enumerate(out):
            self.sig_out[i].state = val

        return self
    
    @property
    def n_in(self) -> int:
        """Get the number of input signals"""
        return len(self.sig_in) if self.sig_in is not None else None
    
    @property
    def n_out(self) -> int:
        """Get the number of output signals

        Note: Cannot be used in the initial `__call__()`
        """
        return len(self.sig_out) if self.sig_out is not None else None

    def _err_addnote(self, e: BaseException, err_msg: str = None, module_signature: bool = True, init: bool = True, fn=None):
        """ Add detailed notes about the module to an error message
        Args:
            e: The exception
            err_msg: Message to add
            module_signature: Add the module signature e.g. `Module 'MathExpression'(Inputs: x, y, z) --> Outputs: val`
            init: Add line location where the module is initialized (used)
            fn: Add line location where the module (method) is implemented in which the error was raised
        """

        if err_msg is not None:
            e.add_note(err_fmt(err_msg))

        if module_signature:
            if self.sig_in is None:
                inp_str = "Inputs not connected"
            elif self.n_in == 0:
                inp_str = "No inputs"
            else:
                inp_str = "Inputs: " + ", ".join([_get_sig_tag(s) for s in self.sig_in])

            if self.sig_out is None:
                out_str = "Outputs not connected"
            elif self.n_out == 0:
                out_str = "No outputs"
            else:
                out_str = "Outputs: " +  ", ".join([_get_sig_tag(s) for s in self.sig_out])

            e.add_note(err_fmt(f"Module '{type(self).__name__}'( " + inp_str + " ) --> " + out_str))

        if init and self._init_loc is not None:
            e.add_note(err_fmt(f"Used in {self._init_loc}"))

        if fn is not None:
            name = f"{fn.__self__.__class__.__name__}.{fn.__name__}{inspect.signature(fn)}"
            try:
                lineno = inspect.getsourcelines(fn)[1]
            except OSError:
                lineno = 1
            filename = inspect.getfile(fn)
            e.add_note(err_fmt(f'Implementation in File "{filename}", line {lineno}, in {name}'))

    def response(self):
        """Calculate the response from sig_in and output this to sig_out"""
        try:
            self._response(*self.sig_in)  # Calculate the actual response
            return self
        except Exception as e:
            self._err_addnote(e, err_msg="Above error was raised when calling response(). Module details:", 
                              fn=self.__call__)
            raise

    def sensitivity(self):
        """Calculate sensitivities using backpropagation

        Based on the sensitivity we get from sig_out, reverse the process and output the new sensitivities to sig_in
        """
        try:
            # Get all sensitivity values of the outputs
            sens_in = self.get_output_sensitivities(as_list=True)

            has_sig_in = self.sig_in is not None and contains_signal(*self.sig_in)
            has_sig_out = self.sig_out is not None and contains_signal(*self.sig_out)
            if not (has_sig_in or has_sig_out):
                return  # Nothing to be run as there are no connected signals

            if self.n_out > 0 and all([s is None for s in sens_in]):
                return  # If none of the adjoint variables is set

            # Calculate the new sensitivities of the inputs
            sens_out = _parse_to_list(self._sensitivity(*sens_in))

            # Check if enough sensitivities are calculated
            if len(sens_out) != self.n_in:
                raise TypeError(f"""Number of sensitivities calculated ({len(sens_out)}) is unequal to 
                                number of input signals ({self.n_in})""")

            # Add the sensitivities to the signals
            for i, ds in enumerate(sens_out):
                if _is_valid_signal(self.sig_in[i]):
                    self.sig_in[i].add_sensitivity(ds)

            return self
        except Exception as e:
            self._err_addnote(e, err_msg="Above error was raised when calling sensitivity(). Module details:", 
                    fn=self._sensitivity)
            raise

    def reset(self):
        """Reset the state of the sensitivities (they are set to zero or to None)"""
        try:
            [s.reset() for s in self.sig_out if _is_valid_signal(s)]
            [s.reset() for s in self.sig_in if _is_valid_signal(s)]
            self._reset()
            return self
        except Exception as e:
            self._err_addnote(e, err_msg="Above error was raised when calling reset(). Module details:", 
                    fn=self.__call__)
            raise

    def get_input_states(self, as_list=False):
        if self.sig_in is None:
            return None
        elif not as_list and self.n_in == 1:
            return self.sig_in[0].state
        else:
            return [s.state if _is_valid_signal(s) else s for s in self.sig_in]

    def get_output_states(self, as_list=False):
        if self.sig_out is None:
            return None
        elif not as_list and self.n_out == 1:
            return self.sig_out[0].state
        else:
            return [s.state if _is_valid_signal(s) else s for s in self.sig_out]

    def get_input_sensitivities(self, as_list=False):
        if self.sig_in is None:
            return None
        elif not as_list and self.n_in == 1:
            return self.sig_in[0].sensitivity
        else:
            return [s.sensitivity if _is_valid_signal(s) else s for s in self.sig_in]

    def get_output_sensitivities(self, as_list=False):
        if self.sig_out is None:
            return None
        elif not as_list and self.n_out == 1:
            return self.sig_out[0].sensitivity
        else:
            return [s.sensitivity if _is_valid_signal(s) else s for s in self.sig_out]

    def __repr__(self):
        if self.sig_in is None:
            inputs = "Unconnected"
        else:
            inputs = ", ".join([_get_sig_tag(s) for s in self.sig_in])
        if self.sig_out is None:
            outputs = "Unconnected"
        else:
            outputs = ", ".join([_get_sig_tag(s) for s in self.sig_out])
        return f"Module {type(self).__name__} ({inputs}) -> ({outputs}) at {hex(id(self))}"

    # METHODS TO BE DEFINED BY USER
    @abstractmethod
    def __call__(self, *args):
        raise NotImplementedError("No response behavior defined")

    def _sensitivity(self, *args):
        if self.n_out > 0 and self.n_in > 0:
            stderr_warning(f"Sensitivity routine is used, but not defined, in {type(self).__name__}")
        return [None for _ in self.sig_in]

    def _reset(self):
        pass


ModulesT = Union[Module, Iterable[Module]]


class Network(Module):
    """Binds multiple Modules together as one Module

    Initialize a network with a number of modules that should be executed consecutively
    >> Network(module1, module2, ...)

    >> Network([module1, module2, ...])

    >> Network((module1, module2, ...))

    Modules can also be constructed using a dictionary based on strings
    >> Network([ {type="module1", sig_in=[sig1, sig2], sig_out=[sig3]},
                 {type="module2", sig_in=[sig3], sig_out=[sig4]} ])

    Appending modules to a network will output the signals automatically
    >> fn = Network()
    >> s_out = fn.append(module1)

    Args:
        print_timing: Print timing of each module inside this Network
    """

    active = []

    def __init__(self, *args, print_timing=False):
        super().__init__()
        self._init_loc = get_init_str()
        self.mods = []  # Empty module list
        self.append(*args)  # Append to module list
        self.print_timing = print_timing

    def __enter__(self):
        if self in Network.active:
            raise ValueError("Network is already activated, cannot activate twice")
        self.active.append(self)
        return self

    def __exit__(self, typ, value, traceback):
        Network.active.remove(self)

    def timefn(self, fn, name=None):
        start_t = time.time()
        fn()
        duration = time.time() - start_t
        if name is None:
            name = f"{fn}"
        if isinstance(self.print_timing, bool):
            tmin = 0.0
        else:
            tmin = self.print_timing
        if duration > tmin:
            print(f"{name} took {time.time() - start_t} s")

    def response(self):
        if self.print_timing is not False:
            start_t = time.time()
            [self.timefn(m.response, name=f'-- Response of "{type(m).__name__}"') for m in self.mods]
            duration = time.time() - start_t
            if isinstance(self.print_timing, bool):
                tmin = 0.0
            else:
                tmin = self.print_timing
            if duration > tmin:
                print(f"-- TOTAL Response took {time.time() - start_t} s")
        else:
            [m.response() for m in self.mods]

    def sensitivity(self):
        if self.print_timing is not False:
            start_t = time.time()
            [self.timefn(m.sensitivity, name=f'-- Sensitivity of "{type(m).__name__}"') for m in reversed(self.mods)]
            duration = time.time() - start_t
            if isinstance(self.print_timing, bool):
                tmin = 0.0
            else:
                tmin = self.print_timing
            if duration > tmin:
                print(f"-- TOTAL Sensitivity took {time.time() - start_t} s")
        else:
            [m.sensitivity() for m in reversed(self.mods)]

    def reset(self):
        [m.reset() for m in reversed(self.mods)]

    def __copy__(self):
        return Network(*self.mods)

    def copy(self):
        return self.__copy__()

    def __len__(self):
        return len(self.mods)

    def __getitem__(self, sel: Union[int, slice]):
        if isinstance(sel, slice) and (isinstance(sel.start, Signal) or isinstance(sel.stop, Signal)):
            if sel.step is not None:
                raise IndexError("When slicing with Signals, step must be None")
            if sel.start is not None and not isinstance(sel.start, Signal):
                raise IndexError(f"Slice start cannot be {type(sel.start)}")
            if sel.stop is not None and not isinstance(sel.stop, Signal):
                raise IndexError(f"Slice stop cannot be {type(sel.stop)}")
            out = self.get_input_cone(sel.start).get_output_cone(sel.stop)
        else:
            mm = self.mods[sel]
            out = Network(mm)

        if len(out) == 0:
            return None
        elif len(out) == 1:
            return out.mods[0]
        else:
            return out

    def __iter__(self):
        return iter(self.mods)

    def __call__(self, *args):
        raise RuntimeError("Cannot re-connect signals in existing network")

    def __repr__(self):
        mod_names = "".join([f"\n\t- {m}" for m in self.mods])
        return f'"{type(self).__name__}" at {hex(id(self))} with modules: {mod_names}'

    def append(self, *newmods):
        modlist = _parse_to_list(*newmods)
        if len(modlist) == 0:
            return

        # Check validity of modules
        for i, m in enumerate(modlist):
            if not _is_valid_module(m):
                raise TypeError(f"Argument #{i} is not a valid module, type='{type(m).__name__}'.")

        # Obtain the internal blocks
        self.mods.extend(modlist)
        return modlist[-1].sig_out[0] if len(modlist[-1].sig_out) == 1 else modlist[-1].sig_out

    @staticmethod
    def _parse_signal_set(sigs: Any) -> Set[Signal]:
        """Parse signals to a set and unpack sliced signals to their original base signal"""
        def dig_to_base(s: Signal):
            return dig_to_base(s.base) if isinstance(s, SignalSlice) else s
        # Filter out constants and sliced signals to get the orignal
        return set([dig_to_base(s) for s in _parse_to_list(sigs) if _is_valid_signal(s)])

    @property
    def sig_in(self):
        """All 'stub' input-signals not generated by any module in the network"""
        all_in, all_out = set(), set()
        for m in self.mods:
            all_in.update(self._parse_signal_set(m.sig_in))
            all_out.update(self._parse_signal_set(m.sig_out))
        return _parse_to_list(all_in - all_out)

    @property
    def sig_out(self):
        """All 'stub' output-signals not used as input by any module in the network"""
        all_in, all_out = set(), set()
        for m in self.mods:
            all_in.update(self._parse_signal_set(m.sig_in))
            all_out.update(self._parse_signal_set(m.sig_out))
        return _parse_to_list(all_out - all_in)

    def get_input_cone(self, fromsig: SignalsT = None, frommod: ModulesT = None):
        # Set of signals to track forward dependence of (this set grows as the original signals change new signals)
        touched_sig = self._parse_signal_set(fromsig)
        frommod = set(_parse_to_list(frommod))  # Set of modules to track dependency
        if len(touched_sig) == 0 and len(frommod) == 0:
            return self
        input_cone = Network()

        for m in self:
            if m in frommod or any([s in touched_sig for s in self._parse_signal_set(m.sig_in)]):
                # This module is dependent on one or more of the touched signals
                if len(m.sig_out) > 0:
                    # Add the output signals that are dependent to the touched set
                    touched_sig.update(self._parse_signal_set(m.sig_out))
                input_cone.append(m)
        return input_cone

    def get_output_cone(self, tosig: SignalsT = None, tomod: ModulesT = None):
        # Set of signals to track backward dependence
        dependent_sig = self._parse_signal_set(tosig)
        tomod = set(_parse_to_list(tomod))  # Set of modules that are being tracked
        if len(dependent_sig) == 0 and len(tomod) == 0:
            return self
        output_cone = list()

        for m in reversed(self):
            if m in tomod or any([s in dependent_sig for s in self._parse_signal_set(m.sig_out)]):
                # One or more of the dependent signals are affected by this module
                if len(m.sig_in) > 0:
                    # Add the input signals of this module to the dependent set
                    dependent_sig.update(self._parse_signal_set(m.sig_in))
                output_cone.append(m)
        return Network(list(reversed(output_cone)))

    def get_subset(
        self, fromsig: SignalsT = None, tosig: SignalsT = None, include_sinks: bool = True, include_sources: bool = True
    ):
        # This includes all modules
        fromsig = self._parse_signal_set(fromsig)
        tosig = self._parse_signal_set(tosig)
        if len(fromsig) == 0 and len(tosig) == 0 and include_sinks and include_sources:
            return self

        # If to/fromsig is not given, use any stale signals as input/output
        minimal_cone = self.get_input_cone(fromsig).get_output_cone(tosig)
        if len(minimal_cone) == 0:
            return Network()

        if len(fromsig) == 0:
            fromsig = set(minimal_cone.sig_in)

        if len(tosig) == 0:
            tosig = set(minimal_cone.sig_out)

        # Find intersecting source modules
        all_sources = set([m for m in self if len(m.sig_in) == 0]) if include_sources else set()
        intersected_sources = set()

        if len(tosig) == 0 and len(fromsig) > 0:
            affected_sig = minimal_cone.sig_out
        else:
            affected_sig = tosig

        for m in all_sources:
            source_cone = self.get_input_cone(frommod=m).get_output_cone(affected_sig)
            if len(source_cone) > 0:
                intersected_sources.add(m)

        # Find intersecting sink modules
        all_sinks = set([m for m in self if len(m.sig_out) == 0]) if include_sinks else set()
        intersected_sinks = set()
        if len(fromsig) == 0 and len(tosig) > 0:
            dependent_sig = minimal_cone.sig_out
        else:
            dependent_sig = fromsig

        for m in all_sinks:
            sink_cone = self.get_output_cone(tomod=m).get_input_cone(dependent_sig)
            if len(sink_cone) > 0:
                intersected_sinks.add(m)

        return self.get_input_cone(fromsig, intersected_sources).get_output_cone(tosig, intersected_sinks)


# Add default global network
Network.active.append(Network())
