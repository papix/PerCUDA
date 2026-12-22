package PerCUDATest;
use v5.40;
use Exporter 'import';
use File::Temp ();
use PerCUDA::Engine::GPU;

our @EXPORT = qw(gpu_available both_engines ndarray_engines);

# Test2 seeds srand with the date, so File::Temp's random names repeat in
# every test of a day; the process id keeps them apart.
my $CACHE = File::Temp->newdir("percuda-test-$$-XXXXXXXX", TMPDIR => 1);
$ENV{PERCUDA_CACHE_DIR} = "$CACHE";

# the engine a test asks for, not the one of the environment
delete $ENV{PERCUDA_ENGINE};

sub gpu_available () {
    state $ok = PerCUDA::Engine::GPU->context_available ? 1 : 0;
    return $ok;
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

1;
