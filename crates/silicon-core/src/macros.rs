/// Clean zero-dependency declarative macro for defining a recursive compile-time-safe silicon module
/// with typed `Signal` / `Bus<const W: usize>` inputs & outputs!
///
/// Generates:
/// - The module struct (fixed or `<const W: usize>`)
/// - Typed input & output structs
/// - `SiliconModule` trait implementation (automatic hierarchical scoping for floorplan & thermal maps)
/// - Ergonomic `Module::wire(b, ...)` constructor
#[macro_export]
macro_rules! silicon_module {
    // Non-generic module
    (
        $(#[$meta:meta])*
        $vis:vis module $name:ident (name = $mod_name:expr) {
            inputs $in_name:ident { $( $in_field:ident : $in_ty:ty ),* $(,)? }
            outputs $out_name:ident { $( $out_field:ident : $out_ty:ty ),* $(,)? }
            build($b:ident, $inp:ident) $body:block
        }
    ) => {
        $(#[$meta])*
        #[derive(Copy, Clone, Debug)]
        $vis struct $name;

        #[derive(Copy, Clone, Debug)]
        $vis struct $in_name {
            $( pub $in_field : $in_ty ),*
        }

        #[derive(Copy, Clone, Debug)]
        $vis struct $out_name {
            $( pub $out_field : $out_ty ),*
        }

        impl $crate::types::SiliconModule for $name {
            type Inputs = $in_name;
            type Outputs = $out_name;
            const NAME: &'static str = $mod_name;

            fn build($b: &mut $crate::netlist::CircuitBuilder, $inp: Self::Inputs) -> Self::Outputs $body
        }

        impl $name {
            #[inline]
            pub fn wire(
                b: &mut $crate::netlist::CircuitBuilder,
                $( $in_field : $in_ty ),*
            ) -> $out_name {
                b.instantiate::<Self>($in_name { $( $in_field ),* })
            }
        }
    };

    // Const-generic parameterized module `<const W: usize>`
    (
        $(#[$meta:meta])*
        $vis:vis module $name:ident <const $w:ident : usize> (name = $mod_name:expr) {
            inputs $in_name:ident { $( $in_field:ident : $in_ty:ty ),* $(,)? }
            outputs $out_name:ident { $( $out_field:ident : $out_ty:ty ),* $(,)? }
            build($b:ident, $inp:ident) $body:block
        }
    ) => {
        $(#[$meta])*
        #[derive(Copy, Clone, Debug)]
        $vis struct $name<const $w: usize>;

        #[derive(Copy, Clone, Debug)]
        $vis struct $in_name<const $w: usize> {
            $( pub $in_field : $in_ty ),*
        }

        #[derive(Copy, Clone, Debug)]
        $vis struct $out_name<const $w: usize> {
            $( pub $out_field : $out_ty ),*
        }

        impl<const $w: usize> $crate::types::SiliconModule for $name<$w> {
            type Inputs = $in_name<$w>;
            type Outputs = $out_name<$w>;
            const NAME: &'static str = $mod_name;

            fn build($b: &mut $crate::netlist::CircuitBuilder, $inp: Self::Inputs) -> Self::Outputs $body
        }

        impl<const $w: usize> $name<$w> {
            #[inline]
            pub fn wire(
                b: &mut $crate::netlist::CircuitBuilder,
                $( $in_field : $in_ty ),*
            ) -> $out_name<$w> {
                b.instantiate::<Self>($in_name { $( $in_field ),* })
            }
        }
    };
}

/// Compile-time-checked bus slicing macro: `bus_slice!(bus, start, len)`.
#[macro_export]
macro_rules! bus_slice {
    ($bus:expr, $start:expr, $len:expr) => {
        ($bus).slice::<{ $start }, { $len }>()
    };
}

/// Compile-time-checked bus concatenation macro: `bus_concat!(lo, hi => TOTAL_WIDTH)`.
#[macro_export]
macro_rules! bus_concat {
    ($lo:expr, $hi:expr => $out:expr) => {
        ($lo).concat::<_, { $out }>($hi)
    };
}

/// Compile-time constant bus literal tied to VDD/GND: `bus_const!(8, 0xFF)`.
#[macro_export]
macro_rules! bus_const {
    ($w:expr, $val:expr) => {
        $crate::types::Bus::<{ $w }>::constant($val as u64)
    };
}
