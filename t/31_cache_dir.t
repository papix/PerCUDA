use v5.40;
use Test2::V0;
use File::Spec;
use PerCUDA::Compiler;

# The directory of compiled kernels: the cache_dir option, else
# $PERCUDA_CACHE_DIR, else $XDG_CACHE_HOME/percuda, else ~/.cache/percuda;
# an empty value counts as unset.

package FakeContext {
    sub compute_capability { return (8, 6) }
}

$CUDA::DriverAPI::VERSION //= 0;    # as when CUDA::DriverAPI is not loaded
sub compiler (%args) { PerCUDA::Compiler->new(context => bless({}, 'FakeContext'), %args) }

# Runs $code with exactly these variables set (HOME is always set).
sub with_env ($env, $code) {
    local %ENV = (HOME => '/home/someone', %$env);
    return $code->();
}

sub dir ($env, %args) {
    with_env($env, sub { compiler(%args)->{cache_dir} });
}

is dir({}), '/home/someone/.cache/percuda', 'default: ~/.cache/percuda';
is dir({ XDG_CACHE_HOME => '/xdg' }),                              '/xdg/percuda', 'XDG_CACHE_HOME wins over ~/.cache';
is dir({ XDG_CACHE_HOME => '/xdg', PERCUDA_CACHE_DIR => '/env' }), '/env', 'PERCUDA_CACHE_DIR wins over XDG_CACHE_HOME';
is dir({ PERCUDA_CACHE_DIR => '/env' }, cache_dir => '/opt'),      '/opt', 'the option wins over both';

is dir({ PERCUDA_CACHE_DIR => '' }), '/home/someone/.cache/percuda', 'an empty PERCUDA_CACHE_DIR is unset';
is dir({ XDG_CACHE_HOME    => '' }), '/home/someone/.cache/percuda', 'an empty XDG_CACHE_HOME is unset';
is dir({ PERCUDA_CACHE_DIR => '', XDG_CACHE_HOME => '/xdg' }), '/xdg/percuda',
    'an empty PERCUDA_CACHE_DIR falls to XDG_CACHE_HOME';
is dir({ PERCUDA_CACHE_DIR => '/env' }, cache_dir => ''),    '/env', "cache_dir => '' is unset";
is dir({ PERCUDA_CACHE_DIR => '/env' }, cache_dir => undef), '/env', 'cache_dir => undef is unset';
is dir({ HOME => '' }), File::Spec->catdir(File::Spec->tmpdir, '.cache', 'percuda'), 'an empty HOME is unset';

like with_env({ PERCUDA_CACHE_DIR => '' }, sub { compiler()->cache_path('source') }),
    qr{\A/home/someone/\.cache/percuda/[0-9a-f]{32}\.bin\z}, 'the cache path is below the default directory';

done_testing;
