
from typing import Optional, List
from pydantic.v1.validators import str_validator

def empty_to_none(v: str) -> Optional[str]:
    if v == '' or v.lower() == "none":
        return None
    return v


def str_to_int_list(v, _):
    if isinstance(v, str):
        val = list(map(int, v.split(',')))
        return val
    else:
        return v


class StrToIntList(str):
    @classmethod
    def __get_validators__(cls):
        yield str_to_int_list


class EmptyStrToNone(str):
    @classmethod
    def __get_validators__(cls):
        yield str_validator
        yield empty_to_none