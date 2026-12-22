package PerCUDATest;
use v5.40;
use Exporter 'import';
use File::Temp ();
use Math::BigInt;
use POSIX      ();
use Test2::API qw(test2_add_callback_exit);
use PerCUDA::Engine::GPU;

our @EXPORT      = qw(gpu_available both_engines ndarray_engines test_seed);
our @EXPORT_OK   = qw(ref_model ref_i32 ref_f32 ref_trunc ref_f2i ref_f2ll ref_mod ref_canon);
our %EXPORT_TAGS = (reference => [@EXPORT_OK]);

# Test2 seeds srand with the date, so File::Temp's random names repeat in
# every test of a day; the process id keeps them apart.
my $CACHE = File::Temp->newdir("percuda-test-$$-XXXXXXXX", TMPDIR => 1);
$ENV{PERCUDA_CACHE_DIR} = "$CACHE";

# the engine a test asks for, not the one of the environment
delete $ENV{PERCUDA_ENGINE};

# Whether a GPU can be used. The tests skip only when there is none to use:
# no CUDA::DriverAPI, no libcuda, or no device (CUDA_ERROR_NO_DEVICE,
# CUDA_ERROR_NOT_INITIALIZED). Any other reason (out of memory, a driver
# error, a CUDA::DriverAPI that is too old) means the GPU tests did not run
# although they could have, so it dies instead of skipping silently.
sub gpu_available () {
    state $ok = PerCUDA::Engine::GPU->context_available ? 1 : _no_gpu_or_die();
    return $ok;
}

sub _no_gpu_or_die () {
    my $why = do {
        local $@;
        eval { PerCUDA::Engine::GPU->context; 1 };
        "$@";
    };
    $why =~ s/\A.*?: no usable GPU \(device 0\): //s;
    return 0
        if $why =~
        m{\ACan't locate CUDA/DriverAPI\.pm|CUDA driver not (?:found|usable)|CUDA_ERROR_NO_DEVICE|CUDA_ERROR_NOT_INITIALIZED};

    # a driver that works and reports no device is also no GPU
    my $count = do {
        local $@;
        eval { CUDA::DriverAPI->device_count } // -1;
    };
    return 0 if $count == 0;
    die "GPU tests cannot run, and it is not for lack of a GPU: $why\n";
}

# Engines to test: perl always, gpu when available.
sub both_engines () { return gpu_available() ? qw(perl gpu) : qw(perl) }

# Engines that accept PDL ndarrays: the gpu engine needs a CUDA::DriverAPI
# with PDL support. Call only after loading PDL.
sub ndarray_engines () {
    state $gpu = gpu_available() && eval {
        my $buffer = PerCUDA::Engine::GPU->context_available->buffer(size => 4);
        $buffer->write_array(PDL->pdl([1]), type => 'f32', rank => 1);
        1;
    };
    return $gpu ? qw(perl gpu) : qw(perl);
}

# Seeds rand for generated cases: a fixed seed by default, PERCUDA_TEST_SEED
# to explore other cases. A failing test names the seed.
sub test_seed ($default) {
    my $seed = $ENV{PERCUDA_TEST_SEED} // $default;
    srand $seed;
    test2_add_callback_exit(
        sub ($ctx, $real, $new) {
            $ctx->diag("generated cases used the seed $seed; rerun with PERCUDA_TEST_SEED=$seed")
                unless $ctx->hub->is_passing;
        }
    );
    return $seed;
}

# --- An independent model of the kernel arithmetic -------------------------
#
# Written from the documented semantics, not from CodeGen::Perl: exact
# integers are Math::BigInt, rounding to single precision is done with
# frexp/ldexp, and nothing here uses pack. A model is per mode: compat and
# exact wrap integers at 32 bits, round to single precision and saturate float
# to int conversions; fast does none of that (the GPU always does).

# Wraps an integer (exact, as a number or a string of digits) to 32 bits.
sub ref_i32 ($v) {
    return Math::BigInt->new("$v")->badd(2**31)->bmod(2**32)->bsub(2**31)->numify;
}

# Rounds a double to the nearest single precision value, ties to even.
sub ref_f32 ($x) {
    return $x if $x != $x || $x == 0 || $x == 9**9**9 || $x == -9**9**9;
    my $sign = $x < 0 ? -1 : 1;
    my (undef, $e) = POSIX::frexp(abs $x);    # abs $x = m * 2**$e, 0.5 <= m < 1
    my $q      = $e - 24 < -149 ? -149 : $e - 24;    # the weight of the last bit kept
    my $scaled = POSIX::ldexp(abs $x, -$q);    # exact; at most 2**24
    my $whole  = POSIX::floor($scaled);
    my $rest   = $scaled - $whole;
    $whole++ if $rest > 0.5 || ($rest == 0.5 && $whole % 2);
    my $r = POSIX::ldexp($whole, $q);
    return $sign * ($r >= 2**128 ? 9**9**9 : $r);
}

# Truncates toward zero; inf and nan stay.
sub ref_trunc ($x) {
    return $x if $x != $x || $x == 9**9**9 || $x == -9**9**9;
    return $x < 0 ? POSIX::ceil($x) : POSIX::floor($x);
}

# float to int as the GPU converts: truncated, saturated, nan is 0.
sub ref_f2i ($x) {
    return 0           if $x != $x;
    return 2147483647  if $x >= 2147483647;
    return -2147483648 if $x <= -2147483648;
    return ref_trunc($x);
}

# float to 64-bit int (what % does with float operands), as a Math::BigInt.
sub ref_f2ll ($x) {
    return Math::BigInt->bzero                       if $x != $x;
    return Math::BigInt->new('9223372036854775807')  if $x >= 2**63;
    return Math::BigInt->new('-9223372036854775808') if $x <= -2**63;
    return Math::BigInt->new(sprintf '%.0f', ref_trunc($x));
}

# The kernel's %: the sign of the divisor, 0 for a divisor of 0 (exact
# integers, as numbers or Math::BigInt).
sub ref_mod ($a, $b) {
    $a = Math::BigInt->new("$a");
    $b = Math::BigInt->new("$b");
    return 0 if $b->is_zero;
    return $a->copy->bmod($b)->numify;    # Math::BigInt's bmod is floored
}

# {mode, wrap, f32, f2i}: what the perl engine computes in $mode.
sub ref_model ($mode) {
    return $mode eq 'fast'
        ? { mode => $mode, wrap => sub ($v) { $v }, f32 => sub ($v) { $v }, f2i => \&ref_trunc }
        : { mode => $mode, wrap => \&ref_i32, f32 => \&ref_f32, f2i => \&ref_f2i };
}

# A value as text, for comparing results exactly (nan equals nan; -0 is 0).
sub ref_canon ($x) {
    return 'nan'  if $x != $x;
    return 'inf'  if $x == 9**9**9;
    return '-inf' if $x == -9**9**9;
    return abs($x) < 2**63 && $x == int $x ? sprintf('%d', $x) : sprintf('%.17g', $x);
}

1;
